#!/bin/sh
# APP=ui (default) serves the Streamlit app; APP=api serves the REST API. Both use $PORT.
PORT="${PORT:-7860}"
if [ "$APP" = "api" ]; then
  exec uvicorn api:app --host 0.0.0.0 --port "$PORT"
else
  exec streamlit run app.py --server.port="$PORT" --server.address=0.0.0.0 --server.headless=true \
    --server.enableXsrfProtection=false --server.enableCORS=false
fi
