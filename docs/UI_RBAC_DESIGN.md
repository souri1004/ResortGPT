# ResortGPT — UI, Module Integration and Access Control (RBAC)

How all four modules appear in one app, which tab shows what, and how different users see only what they're allowed to.

---

## 1. How the modules connect

```mermaid
flowchart LR
    U[User logs in] --> UI[Streamlit app<br/>shows only allowed tabs]
    UI -->|JWT with role + scope| GW[FastAPI<br/>auth middleware + permission check]
    GW --> F[Forecast service<br/>Domain 1]
    GW --> T[Token service<br/>Domain 3]
    GW --> C[Concierge service<br/>Domain 2]
    GW --> P[Platform service<br/>MLflow · evals · drift<br/>Domain 4]
    C -- tool call, same user context --> F
    C -- tool call, same user context --> T
    F & T & C --> D[(Shared curated data)]
    GW --> A[(Audit log)]
```

**Rules**
- The UI **never** reads data or models directly. It only calls the API, so every request passes the same permission check.
- The API decides access, not the UI. Hiding a tab is for convenience; the API still blocks the call if the role lacks permission.
- The concierge calls the forecast and token services **with the logged-in user's context**, so a member chatting can never get another member's balance or a fraud score through the chatbot.
- Every sensitive action (viewing a fraud case, blocking an account, changing roles) is written to the audit log.

---

## 2. Tabs

| # | Tab | What's on it | Module |
|---|---|---|---|
| 1 | **Overview** | KPI cards: 90-day revenue forecast, occupancy, token liability, open fraud cases; top 5 actions with $ impact | All |
| 2 | **Revenue forecast** | Resort/region picker, 90-day chart with low/likely/high band, demand drivers (SHAP), pricing and staffing actions, backtest accuracy | D1 |
| 3 | **Token economy** | Liability, breakage, redemption speed, health score, redemption forecast, what-if sliders (earn promo, expiry change), token flow Sankey | D3 |
| 4 | **Fraud center** | Case queue ranked by $ at risk, reason codes, transfer-ring graph, actions: dismiss / escalate / freeze (freeze needs a second approver) | D3 |
| 5 | **Segments** | 5 personas with size, liability share, and suggested campaign per segment | D3 |
| 6 | **Concierge** | Chat with citations panel, follow-up chips, "How I answered" trace (trace visible to staff only) | D2 |
| 7 | **Platform and quality** | Model registry versions, forecast backtest, RAG eval scores, drift reports, LLM cost and latency | D4 |
| 8 | **Admin** | Users and roles, resort/region scope assignment, audit log viewer | RBAC |

Members get a separate, simpler view: **My vacation** (concierge chat + own balance, tier and upgrade progress). They never see the staff tabs.

---

## 3. Roles

| Role | Who | Scope |
|---|---|---|
| `member` | Timeshare owner / loyalty member | Own data only |
| `support_agent` | Member-services staff | Any member, PII masked except last 4 digits |
| `resort_manager` | Runs one or more resorts | Only assigned resorts |
| `regional_director` | Oversees a region | All resorts in assigned region(s) |
| `fraud_analyst` | Risk team | All token data, full fraud detail |
| `finance_exec` | Finance / leadership | Company-wide aggregates, no member PII |
| `ml_admin` | AI platform team | Platform tab + user admin, no business PII |

---

## 4. Permission matrix

✅ full · 👁 read-only · 🔒 own scope only · ❌ hidden and blocked

| Tab / action | member | support_agent | resort_manager | regional_director | fraud_analyst | finance_exec | ml_admin |
|---|---|---|---|---|---|---|---|
| Overview | ❌ | ❌ | 🔒 own resorts | 🔒 own region | 👁 token KPIs only | ✅ | ❌ |
| Revenue forecast | ❌ | ❌ | 🔒 own resorts | 🔒 own region | ❌ | 👁 | ❌ |
| Change pricing recommendation status | ❌ | ❌ | 🔒 | 🔒 | ❌ | ❌ | ❌ |
| Token economy | ❌ | ❌ | ❌ | 👁 own region | ✅ | ✅ | ❌ |
| What-if scenarios | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| Fraud center: view cases | ❌ | ❌ | ❌ | ❌ | ✅ | 👁 totals only | ❌ |
| Fraud center: freeze account | ❌ | ❌ | ❌ | ❌ | ✅ + second approver | ❌ | ❌ |
| Segments | ❌ | ❌ | ❌ | 👁 | ✅ | ✅ | ❌ |
| Concierge chat | 🔒 self | ✅ on behalf of a member | 👁 policy questions | 👁 policy questions | ❌ | ❌ | 👁 test mode |
| Concierge trace view | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ |
| Platform and quality | ❌ | ❌ | ❌ | ❌ | ❌ | 👁 cost only | ✅ |
| Admin (users, roles, audit) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |

---

## 5. How it's implemented

**RBAC + scope (attribute) checks.** The role decides *which features*; the scope decides *which rows*.

`configs/rbac.yaml`
```yaml
roles:
  member:            {permissions: [concierge:chat:self, wallet:read:self]}
  support_agent:     {permissions: [concierge:chat:any, concierge:trace, member:read:masked]}
  resort_manager:    {permissions: [overview:read, forecast:read, forecast:act], scope: resorts}
  regional_director: {permissions: [overview:read, forecast:read, forecast:act, tokens:read, segments:read], scope: regions}
  fraud_analyst:     {permissions: [overview:read:tokens, tokens:read, fraud:read, fraud:act, segments:read]}
  finance_exec:      {permissions: [overview:read, forecast:read, tokens:read, tokens:whatif, fraud:read:summary, segments:read, platform:read:cost]}
  ml_admin:          {permissions: [platform:read, concierge:trace, concierge:chat:test, admin:users, admin:audit]}
pii:
  masked_for: [support_agent, resort_manager, regional_director, finance_exec, ml_admin]
```

| Piece | How |
|---|---|
| Login | Demo users in `configs/demo_users.yaml` (hashed passwords, one per role). Production: Microsoft Entra ID SSO with groups mapped to roles |
| Token | API issues a JWT: `{sub, role, scope: {resorts | regions | member_id}}`, 1-hour expiry |
| API check | FastAPI dependency `require("forecast:read")` on every route; returns 403 if missing |
| Row filter | Services take a `UserContext` and filter: `WHERE resort_id IN ctx.resorts`. Done in the service layer so the UI, the API and the concierge tools all get it |
| PII masking | Response serializers mask name, email, phone for roles in `masked_for` |
| Concierge | `UserContext` is passed into every tool. `get_token_balance(member_id)` raises if a `member` asks for someone else. Tool allow-lists are per role |
| Two-person rule | `fraud:act` freeze creates a pending action; a second fraud analyst must approve |
| Audit | Append-only table: who, role, action, target, time, result. Viewable in Admin |
| UI | On login, the app reads the role's permissions and builds only the allowed tabs |

**Demo tip:** add a role switcher on the login page with one demo user per role. Showing the same app as a member, a resort manager and a fraud analyst is a strong 30-second moment for the panel (governance and security marks in Domain 4).

---

## 6. Where this lives in the code

```
src/resortgpt/
├── auth/
│   ├── rbac.py          # load rbac.yaml, has_permission(), require() dependency
│   ├── context.py       # UserContext(user_id, role, resorts, regions, member_id)
│   ├── jwt.py           # issue / verify tokens
│   ├── masking.py       # PII masking per role
│   └── audit.py         # write_audit(...)
├── api/routes/          # forecast.py, tokens.py, fraud.py, concierge.py, platform.py, admin.py
└── ui/
    ├── app.py           # login → build tabs from permissions
    └── pages/           # overview.py, forecast.py, tokens.py, fraud.py, segments.py,
                         # concierge.py, platform.py, admin.py, my_vacation.py
tests/auth/              # one test per role: allowed routes 200, others 403; scope filter tests
```
