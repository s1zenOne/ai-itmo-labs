-- Legacy rows receive an identity. Their original parents cannot be inferred safely.
ALTER TABLE trace_spans
    ADD COLUMN span_id uuid NOT NULL DEFAULT gen_random_uuid(),
    ADD COLUMN parent_span_id uuid,
    ADD CONSTRAINT trace_spans_identity UNIQUE (trace_id, span_id),
    ADD CONSTRAINT trace_spans_parent FOREIGN KEY (trace_id, parent_span_id)
        REFERENCES trace_spans (trace_id, span_id),
    ADD CONSTRAINT trace_spans_not_self CHECK (parent_span_id <> span_id);
