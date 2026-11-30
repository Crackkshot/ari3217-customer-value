CREATE TABLE IF NOT EXISTS prediction_logs (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    prediction_type TEXT NOT NULL,
    customer TEXT NOT NULL,
    model_version TEXT NOT NULL,
    input_features JSONB NOT NULL,
    prediction JSONB NOT NULL,
    latency_ms DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_prediction_created
ON prediction_logs(created_at);

CREATE INDEX IF NOT EXISTS idx_prediction_version
ON prediction_logs(model_version);

CREATE INDEX IF NOT EXISTS idx_prediction_type
ON prediction_logs(prediction_type);
