import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from transformers import BertTokenizer
import os
import math
import numpy as np

app = Flask(__name__)

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "../models/sbert_climate_fever.pt" # Path relative to app/ directory execution usually
                                         # But we will run from project root or handle paths carefully
                                         # Let's assume running from project root: python app/app.py
                                         # Then path is models/sbert_climate_fever.pt
MODEL_PATH_REL = "models/sbert_climate_fever.pt"

# --- Model Definitions (Must match training Code) ---
# Copied from A4_Solution.ipynb

n_layers = 2    
n_heads  = 4    
d_model  = 256  
d_ff = 256 * 4  
d_k = d_v = 64  
n_segments = 2
max_len = 128
vocab_size = 5004 # Custom vocab size from training

class Embedding(nn.Module):
    def __init__(self):
        super(Embedding, self).__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)  # token embedding
        self.pos_embed = nn.Embedding(max_len, d_model)      # position embedding
        self.seg_embed = nn.Embedding(n_segments, d_model)  # segment(token type) embedding
        self.norm = nn.LayerNorm(d_model)
        # Initialize weights to avoid large initial loss
        self.tok_embed.weight.data.normal_(0, 0.1)
        self.pos_embed.weight.data.normal_(0, 0.1)
        self.seg_embed.weight.data.normal_(0, 0.1)

    def forward(self, x, seg):
        seq_len = x.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=x.device)
        pos = pos.unsqueeze(0).expand_as(x)  # (len,) -> (bs, len)
        embedding = self.tok_embed(x) + self.pos_embed(pos) + self.seg_embed(seg)
        return self.norm(embedding)

def get_attn_pad_mask(seq_q, seq_k):
    batch_size, len_q = seq_q.size()
    batch_size, len_k = seq_k.size()
    # eq(zero) is PAD token
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # batch_size x 1 x len_k(=len_q), one is masking
    return pad_attn_mask.expand(batch_size, len_q, len_k)  # batch_size x len_q x len_k

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, Q, K, V, attn_mask):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k) # scores : [batch_size x n_heads x len_q(=len_k) x len_k(=len_q)]
        scores.masked_fill_(attn_mask, -1e9) # Fills elements of self tensor with value where mask is one.
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V)
        return context, attn

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()
        self.W_Q = nn.Linear(d_model, d_k * n_heads)
        self.W_K = nn.Linear(d_model, d_k * n_heads)
        self.W_V = nn.Linear(d_model, d_v * n_heads)
        self.linear = nn.Linear(n_heads * d_v, d_model) # Defined in init
        self.layer_norm = nn.LayerNorm(d_model) # Defined in init

    def forward(self, Q, K, V, attn_mask):
        # q: [batch_size x len_q x d_model], k: [batch_size x len_k x d_model], v: [batch_size x len_k x d_model]
        residual, batch_size = Q, Q.size(0)
        # (B, S, D) -proj-> (B, S, D) -split-> (B, S, H, W) -trans-> (B, H, S, W)
        q_s = self.W_Q(Q).view(batch_size, -1, n_heads, d_k).transpose(1,2)  # q_s: [batch_size x n_heads x len_q x d_k]
        k_s = self.W_K(K).view(batch_size, -1, n_heads, d_k).transpose(1,2)  # k_s: [batch_size x n_heads x len_k x d_k]
        v_s = self.W_V(V).view(batch_size, -1, n_heads, d_v).transpose(1,2)  # v_s: [batch_size x n_heads x len_k x d_v]

        attn_mask = attn_mask.unsqueeze(1).repeat(1, n_heads, 1, 1) # attn_mask : [batch_size x n_heads x len_q x len_k]

        # context: [batch_size x n_heads x len_q x d_v], attn: [batch_size x n_heads x len_q(=len_k) x len_k(=len_q)]
        context, attn = ScaledDotProductAttention()(q_s, k_s, v_s, attn_mask)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, n_heads * d_v) # context: [batch_size x len_q x n_heads * d_v]
        output = self.linear(context)
        return self.layer_norm(output + residual), attn # output: [batch_size x len_q x d_model]

class PoswiseFeedForwardNet(nn.Module):
    def __init__(self):
        super(PoswiseFeedForwardNet, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # (batch_size, len_seq, d_model) -> (batch_size, len_seq, d_ff) -> (batch_size, len_seq, d_model)
        return self.fc2(F.gelu(self.fc1(x)))

class EncoderLayer(nn.Module):
    def __init__(self):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MultiHeadAttention()
        self.pos_ffn       = PoswiseFeedForwardNet()

    def forward(self, enc_inputs, enc_self_attn_mask):
        enc_outputs, attn = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs, enc_self_attn_mask) # enc_inputs to same Q,K,V
        enc_outputs = self.pos_ffn(enc_outputs) # enc_outputs: [batch_size x len_q x d_model]
        return enc_outputs, attn

class BERT(nn.Module):
    def __init__(self):
        super(BERT, self).__init__()
        self.embedding = Embedding()
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n_layers)])
        self.fc = nn.Linear(d_model, d_model)
        self.activ = nn.Tanh()
        self.linear = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

        self.classifier = nn.Linear(d_model, 2)
        # decoder is shared with embedding layer
        embed_weight = self.embedding.tok_embed.weight
        n_vocab, n_dim = embed_weight.size()
        self.decoder = nn.Linear(n_dim, n_vocab, bias=False)
        self.decoder.weight = embed_weight
        self.decoder_bias = nn.Parameter(torch.zeros(n_vocab))

    def forward(self, input_ids, segment_ids, masked_pos=None):
        # NOTE: masked_pos is optional here because for S-BERT we only need 'output'
        # But to be consistent with NLI/Notebook forward pass, we handle it if provided
        # or just run through.
        
        output = self.embedding(input_ids, segment_ids)
        enc_self_attn_mask = get_attn_pad_mask(input_ids, input_ids)
        for layer in self.layers:
            output, enc_self_attn = layer(output, enc_self_attn_mask)
        # output : [batch_size, len, d_model], attn : [batch_size, n_heads, d_mode, d_model]

        # 1. predict next sentence
        # it will be decided by first token(CLS)
        h_pooled   = self.activ(self.fc(output[:, 0])) # [batch_size, d_model]
        logits_nsp = self.classifier(h_pooled) # [batch_size, 2]

        # 2. predict the masked token
        if masked_pos is not None:
            masked_pos = masked_pos[:, :, None].expand(-1, -1, output.size(-1)) # [batch_size, max_pred, d_model]
            h_masked = torch.gather(output, 1, masked_pos) # masking position [batch_size, max_pred, d_model]
            h_masked  = self.norm(F.gelu(self.linear(h_masked)))
            logits_lm = self.decoder(h_masked) + self.decoder_bias # [batch_size, max_pred, n_vocab]
            return logits_lm, logits_nsp, output
        else:
            return None, logits_nsp, output # S-BERT inference only needs output

class SBERT(nn.Module):
    def __init__(self, bert_model):
        super(SBERT, self).__init__()
        self.bert = bert_model
        # 3 * d_model because we concat u, v, |u-v|
        self.classifier = nn.Linear(d_model * 3, 3)

    def forward(self, premise_ids, premise_seg, hypothesis_ids, hypothesis_seg):
        # Make dummy masked_pos for BERT forward (it's not used for encoding really, but input requires it)
        # Creating a dummy masked_pos of shape [batch_size, 1] filled with 0
        dummy_masked_pos = torch.zeros((premise_ids.size(0), 1), dtype=torch.long).to(premise_ids.device)

        # Encode Premise (u)
        _, _, output_u = self.bert(premise_ids, premise_seg, dummy_masked_pos)
        # Mean Pooling
        mask_u = (premise_ids != 0).unsqueeze(-1).float() # [batch, len, 1]
        u = torch.sum(output_u * mask_u, dim=1) / torch.clamp(mask_u.sum(dim=1), min=1e-9)

        # Encode Hypothesis (v)
        _, _, output_v = self.bert(hypothesis_ids, hypothesis_seg, dummy_masked_pos)
        mask_v = (hypothesis_ids != 0).unsqueeze(-1).float()
        v = torch.sum(output_v * mask_v, dim=1) / torch.clamp(mask_v.sum(dim=1), min=1e-9)

        # Classifier: concatenate u, v, |u-v|
        uv_abs = torch.abs(u - v)
        features = torch.cat([u, v, uv_abs], dim=-1)

        logits = self.classifier(features)
        return logits, u, v # returning u, v for cosine sim later if needed

# --- Model Management ---
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
models = {}
MODEL_FILES = {
    'climate_fever': 'models/sbert_climate_fever.pt',
    'snli': 'models/sbert_snli.pt',
    'mnli': 'models/sbert_mnli.pt'
}

def get_model(model_name):
    # Handle custom input scenario
    if model_name == 'custom':
        model_name = 'climate_fever'

    # Load model on demand or return cached
    if model_name in models:
        return models[model_name]
    
    # Check if model name is known
    if model_name not in MODEL_FILES:
        print(f"Warning: Unknown model name '{model_name}'.")
        return None

    rel_path = MODEL_FILES[model_name]
    path = f"../{rel_path}"
    
    if not os.path.exists(path):
        # Fallback to local path if running from app folder
        path = rel_path
    
    if not os.path.exists(path):
        print(f"Model file not found at {path}")
        return None
        
    print(f"Loading {model_name} from {path}...")
    try:
        bert = BERT()
        model = SBERT(bert)
        # Suppress FutureWarning for internal model loading
        state_dict = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state_dict, strict=False)
        model.to(DEVICE)
        model.eval()
        models[model_name] = model
        return model
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        return None

# Pre-load default
get_model('climate_fever')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    sentence1 = data.get('sentence1', '')
    sentence2 = data.get('sentence2', '')
    model_type = data.get('model_type', 'climate_fever') # Default
    
    if not sentence1 or not sentence2:
        return jsonify({'error': 'Both sentences are required'}), 400
    
    # Get specific model
    model = get_model(model_type)
    
    if model is None:
        # Fallback to whatever is loaded or error
        if models:
            model = list(models.values())[0]
            print(f"Warning: Requested {model_type} not found, using fallback.")
        else:
            return jsonify({'error': f'Model {model_type} not trained/found. Please train it first!'}), 404
        
    # Tokenize
    # Tokenize
    inputs_a = tokenizer(sentence1, max_length=128, truncation=True, padding='max_length')
    inputs_b = tokenizer(sentence2, max_length=128, truncation=True, padding='max_length')
    
    p_ids = torch.tensor(inputs_a['input_ids']).unsqueeze(0).to(DEVICE)
    p_seg = torch.tensor(inputs_a['token_type_ids']).unsqueeze(0).to(DEVICE)
    h_ids = torch.tensor(inputs_b['input_ids']).unsqueeze(0).to(DEVICE)
    h_seg = torch.tensor(inputs_b['token_type_ids']).unsqueeze(0).to(DEVICE)
    
    # Clamp inputs to vocab size (handle OOV from standard tokenizer)
    p_ids[p_ids >= vocab_size] = 1 # [UNK]
    h_ids[h_ids >= vocab_size] = 1 # [UNK]
    
    with torch.no_grad():
        logits, u, v = model(p_ids, p_seg, h_ids, h_seg)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        
    # Labels: entailment, neutral, contradiction
    # Note: SNLI/MNLI/Climate-FEVER generally follow Entailment(0), Neutral(1), Contradiction(2)
    # BUT check the mapping in notebooks. 
    # Climate-Fever: 0:Supports(Entailment), 1:Refutes(Contradiction), 2:NEI(Neutral) -> Re-mapped in NB to 0, 2, 1?
    # Let's check training NB mapping.
    # In A4_Climate_FEVER.ipynb: label_map = {0: 0, 1: 2, 2: 1} -> 0:Entailment, 2:Contradiction, 1:Neutral
    # In standard SNLI/MNLI: 0:Entailment, 1:Neutral, 2:Contradiction
    
    # We need to map probs correctly based on model_type
    if model_type == 'climate_fever':
        # Trained with: 0=Entailment, 1=Neutral, 2=Contradiction (Based on my previous fix? Wait, check mapping in NB)
        # NB: label_map = {0: 0, 1: 2, 2: 1} -> This means original 0->0, 1->2, 2->1.
        # So Model Outputs: Class 0=Entailment, Class 1=Neutral, Class 2=Contradiction
        # Wait, if map is {0:0, 1:2, 2:1}, then Evidence Label 0 (Supports) -> Class 0
        # Evidence Label 1 (Refutes) -> Class 2
        # Evidence Label 2 (NEI) -> Class 1
        # So Class indices: 0=Entailment, 1=Neutral, 2=Contradiction.
        labels = ['Entailment', 'Neutral', 'Contradiction']
    else:
        # SNLI/MNLI standard: 0=Entailment, 1=Neutral, 2=Contradiction
        labels = ['Entailment', 'Neutral', 'Contradiction']

    # Result dict
    result = {label: float(prob) for label, prob in zip(labels, probs)}
    prediction = labels[np.argmax(probs)]
    
    return jsonify({
        'prediction': prediction,
        'probabilities': result,
        'used_model': model_type
    })

if __name__ == '__main__':
    app.run(debug=True, port=8000)
