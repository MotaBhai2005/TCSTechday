# TechDay AI Innovation Challenge — Sample Knowledge Base

## Overview
Welcome to the TechDay AI Innovation Challenge! This sample document is included so you can immediately test document ingestion, vector retrieval, and grounded Gemini responses.

## Judging Criteria
Teams are evaluated across four weighted dimensions:
1. **Grounded Accuracy (35%)**: Responses must accurately cite retrieved evidence without fabricating numbers or policies.
2. **Latency & Reliability (25%)**: Fast response streaming, clean error handling, and resilient API key management under load.
3. **Architecture & Extensibility (20%)**: Modular ingestion, chunking, vector storage, and clean REST APIs.
4. **User Experience (20%)**: Intuitive web interface with source inspection, model controls, and clear citations.

## Submission Guidelines
- Submit your repository link and a 3-minute live demo video before 17:00 IST.
- Include a `.env.example` file and never commit real Gemini API keys to Git.
- Ensure at least one reproducible test suite (`pytest`) passes cleanly.

## Recommended Configuration
- Default generation model: `gemini-3.8-flash` for low-latency reasoning, or `gemini-3.1-pro` for complex multi-document synthesis.
- Default embedding model: `gemini-embedding-001` with `RETRIEVAL_DOCUMENT` at index time and `RETRIEVAL_QUERY` at query time.
- Recommended chunk size: `900` characters with `150` characters overlap.
