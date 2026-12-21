## Motivation

The project currently locks Pydantic AI 1.75.0. Evaluate upgrading to a current stable release in a separate change to obtain maintained dependencies and newer provider capabilities.

## Acceptance criteria

- Review the v1-to-v2 migration guide and release notes, including changed defaults and removed APIs.
- Preserve and regression-test OpenAI, Azure, AWS Bedrock, Google, TEI, and OpenAI-compatible chat and embedding integrations as applicable. Azure and Bedrock support are required; explicitly include any provider extras required by the newer package.
- Preserve routing, authentication, security controls, limits, sanitized errors, and response schemas.
- Update dependency constraints and uv.lock reproducibly; document migration and deployment implications.
- Use mocked upstream tests and do not require paid live API calls by default.

This is a separate follow-up to the OpenAI-compatible backend work.
