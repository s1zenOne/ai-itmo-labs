ALTER TABLE confirmations ADD COLUMN source_turn_id bigint
    REFERENCES dialog_turns(id) ON DELETE SET NULL;

CREATE TABLE delivery_preferences (
    user_id bigint PRIMARY KEY REFERENCES students(user_id),
    chat_id bigint NOT NULL,
    city jsonb,
    briefing boolean NOT NULL DEFAULT false,
    revision bigint NOT NULL DEFAULT 0
);
CREATE TABLE city_choices (
    id uuid PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES students(user_id),
    city jsonb NOT NULL,
    expires_at timestamptz NOT NULL
);
CREATE INDEX city_choices_owner ON city_choices (user_id);
CREATE TABLE notifications (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    event_key text NOT NULL UNIQUE,
    user_id bigint NOT NULL REFERENCES students(user_id),
    kind text NOT NULL CHECK (kind IN ('reminder', 'briefing')),
    reminder_id uuid REFERENCES reminders(id),
    local_date date,
    timezone text NOT NULL,
    consent_revision bigint,
    due_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    available_at timestamptz NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'claimed', 'sent', 'missed', 'failed', 'cancelled')),
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    lease_until timestamptz,
    claim_id uuid,
    sent_at timestamptz,
    error_code text
);
CREATE INDEX available_notifications ON notifications (available_at, due_at)
    WHERE status IN ('pending', 'claimed');

CREATE TABLE traces (
    id uuid PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES students(user_id),
    occurred_at timestamptz NOT NULL,
    kind text NOT NULL
);
CREATE INDEX trace_owner_latest ON traces (user_id, occurred_at DESC);
CREATE TABLE trace_spans (
    trace_id uuid NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
    position integer NOT NULL,
    component text NOT NULL,
    operation text NOT NULL,
    status text NOT NULL,
    duration_ms integer NOT NULL CHECK (duration_ms >= 0),
    tool_name text,
    model_name text,
    input_tokens integer,
    output_tokens integer,
    confidence real,
    PRIMARY KEY (trace_id, position)
);
