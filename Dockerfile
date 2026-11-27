
FROM python:3.11-slim

RUN apt-get update && apt-get install -y ffmpeg unzip

WORKDIR /app

COPY . .

RUN unzip -q viralclip_ai_2.0_project.zip -d /tmp/project \
 && cp -a /tmp/project/viralclip_ai_2/. /app/

RUN pip install --no-cache-dir -r requirements.txt

ENV PORT=10000

CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
