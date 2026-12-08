CREATE TABLE students (
    user_id bigint PRIMARY KEY,
    mode text NOT NULL DEFAULT 'study' CHECK (mode IN ('study', 'translate', 'quiz')),
    temperature numeric(2,1) NOT NULL DEFAULT 0.7 CHECK (temperature IN (0.0, 0.3, 0.7, 1.0))
);
CREATE TABLE dialog_turns (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES students(user_id),
    question text NOT NULL,
    answer text
);
CREATE INDEX dialog_by_student ON dialog_turns (user_id, id DESC);
