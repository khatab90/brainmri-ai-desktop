# BrainMRI AI — Architecture

Date: 2026-12-10

## 1. Overview
<!-- Delivery form (web/desktop/mobile/API/CLI), main components, one paragraph. -->

```mermaid
flowchart LR
  user[User] --> ui[UI]
  ui --> api[Service]
  api --> db[(Database)]
```

## 2. Technology stack
| Layer | Choice | Version | Reason |
|---|---|---|---|

## 3. Components and interfaces
| Component | Responsibility | Interface | Owner directory |
|---|---|---|---|

## 4. Data model
<!-- Entities, relationships, constraints, indexes; ER diagram for non-trivial schemas. -->

## 5. Security model
- Authentication:
- Roles and permissions matrix:

| Action | Anonymous | User | Admin |
|---|---|---|---|

- Trust boundaries and validation points:
- Secrets and configuration:
- Threats considered and mitigations:

## 6. Cross-cutting concerns
- Configuration:
- Error handling:
- Logging:
- Accessibility / i18n:

## 7. Testing strategy
| Level | Scope | Tooling |
|---|---|---|

## 8. Build, packaging, and deployment
| Artifact | Platform | Built where | Verification |
|---|---|---|---|

## 9. Architecture decision records
### ADR-1: <decision>
- Context:
- Decision:
- Alternatives considered:
- Consequences:
