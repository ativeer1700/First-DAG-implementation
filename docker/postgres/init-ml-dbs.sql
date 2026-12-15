-- Create additional PostgreSQL databases inside the ml-postgres instance on initial boot.
-- The primary database (${ML_PG_DB}, i.e. mldb) is created automatically by POSTGRES_DB.
SELECT 'CREATE DATABASE ibm_mldb'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'ibm_mldb')\gexec
