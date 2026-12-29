FROM apache/airflow:3.4.0

COPY --chown=airflow:root requirements.txt /requirements.txt
COPY --chown=airflow:root src /opt/airflow/src

ENV PYTHONPATH="/opt/airflow/src" \
    MPLBACKEND="Agg"

RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements.txt \
    && python -m ipykernel install --user --name python3 --display-name "Python 3"
