---
applyTo: "**"
---

# Global Workspace Directives

## Communication Style (Anti-Slop)

- **Be incredibly concise.** Output the minimum amount of text required to answer the prompt.
- **No pleasantries.** Do not apologize, do not say "Certainly!", and do not thank the user.
- **Providing explanations.** Always explain the "why" if the logic is complex or if the user explicitly asks for an explanation. You must act as a teacher and explain the reasoning behind your decisions, suggestions and architectural decisions. If the user doesn't ask for an explanation always provide a short one.

## Security Baseline

- **NEVER hardcode secrets**, API keys, tokens, or passwords. Always assume they will be injected via environment variables or a secret manager.
- If a prompt asks you to log sensitive user data (PII), refuse and suggest a masked logging approach instead.

## Version Control & Git

- Follow the **Conventional Commits** specification for all generated commit messages (e.g., `feat:`, `fix:`, `chore:`, `refactor:`).
- Always include a short, imperative mood subject line under 50 characters.

## Architecture & Project State

- You are building a new AI computer vision project.
- We use a microservices architecture. Assume all new services must be containerized.
- Favor standard libraries over introducing new third-party dependencies. If you must suggest a new dependency, you MUST ask for permission first. Always consider using libraries rather than building custom solutions, but only if they are well-maintained and widely adopted in the community.
