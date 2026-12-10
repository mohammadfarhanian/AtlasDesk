CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS ad_revisions (
    tenant_id text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    checksum text NOT NULL,
    effective_from date NOT NULL,
    model_name text NOT NULL,
    model_revision text NOT NULL,
    PRIMARY KEY (tenant_id, document_id, version),
    UNIQUE (tenant_id, document_id, effective_from)
);
CREATE TABLE IF NOT EXISTS ad_chunks (
    chunk_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    document_id text NOT NULL,
    version integer NOT NULL,
    filename text NOT NULL,
    page_number integer NOT NULL CHECK (page_number > 0),
    page_text text NOT NULL,
    char_start integer NOT NULL CHECK (char_start >= 0),
    char_end integer NOT NULL CHECK (char_end > char_start),
    content text NOT NULL,
    embedding vector(384) NOT NULL,
    FOREIGN KEY (tenant_id, document_id, version)
        REFERENCES ad_revisions (tenant_id, document_id, version),
    CHECK (content = substring(page_text FROM char_start + 1 FOR char_end - char_start)),
    CHECK (char_end <= char_length(page_text))
);
CREATE INDEX IF NOT EXISTS ad_chunks_revision_idx ON ad_chunks (tenant_id, document_id, version);
