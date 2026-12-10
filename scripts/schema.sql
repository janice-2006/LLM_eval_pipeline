-- Select the target database in MySQL Workbench before running this file.
CREATE TABLE IF NOT EXISTS eval_runs (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    run_at DATETIME NOT NULL,
    git_commit VARCHAR(40) NOT NULL,
    prompt_version VARCHAR(16) NOT NULL,
    model VARCHAR(128) NOT NULL,
    metric VARCHAR(64) NOT NULL,
    avg_score DECIMAL(8, 5) NOT NULL,
    pass_rate DECIMAL(8, 5) NOT NULL,
    avg_latency_ms DECIMAL(14, 3) NOT NULL,
    total_tokens BIGINT UNSIGNED NOT NULL,
    PRIMARY KEY (id),
    INDEX idx_eval_runs_time_metric (run_at, metric),
    INDEX idx_eval_runs_prompt_commit (prompt_version, git_commit)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
