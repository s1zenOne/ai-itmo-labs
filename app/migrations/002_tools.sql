ALTER TABLE students ADD COLUMN timezone text;
CREATE TABLE reminder_drafts (
    user_id bigint PRIMARY KEY REFERENCES students(user_id),
    task text,
    local_time timestamptz,
    timezone text,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE confirmations (
    id uuid PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES students(user_id),
    message_id bigint NOT NULL,
    task text NOT NULL CHECK (char_length(task) BETWEEN 1 AND 500),
    remind_at timestamptz NOT NULL,
    timezone text NOT NULL,
    route text NOT NULL,
    approved_at timestamptz,
    expires_at timestamptz NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'cancelled', 'confirmed')),
    UNIQUE (user_id, message_id)
);
CREATE TABLE reminders (
    id uuid PRIMARY KEY REFERENCES confirmations(id),
    user_id bigint NOT NULL REFERENCES students(user_id),
    task text NOT NULL,
    remind_at timestamptz NOT NULL,
    timezone text NOT NULL
);
CREATE INDEX reminders_by_student ON reminders (user_id, remind_at);
CREATE TABLE tool_decisions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES students(user_id),
    occurred_at timestamptz NOT NULL DEFAULT now(),
    action text NOT NULL,
    result text NOT NULL,
    elapsed_ms integer NOT NULL CHECK (elapsed_ms >= 0)
);
CREATE INDEX last_decision ON tool_decisions (user_id, id DESC);
