# NychieChess — Offline Policy/Value Engine & Self-Play (Phase 7)

Dedicated experimental chess policy/value network, replay buffer, and versioned checkpoint trainer evaluated against fixed Stockfish settings.

## Policy & Scope Boundaries
- **Strictly Offline / Local Self-Play Only**: Never connected to `chess.com` competitive play or any screen-tapping / UI coordinate automation.
- **Separate from Language Models**: Never shares weights or runtime memory with `Qwen` / `Nychie-Nova`.
- **Hardware Guards**: Enforces battery, thermal (`<= 40°C`), and RAM ceilings on `TB-7304F`; storage backed at `/storage/6328-1917/nychie/games/`.
