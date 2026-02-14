FROM python:3.9

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt

# Install CPU-only PyTorch to reduce image size and build time
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY . .

CMD ["gunicorn", "-b", "0.0.0.0:7860", "app.app:app"]
