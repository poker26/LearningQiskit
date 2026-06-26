# Задача агенту: веб-парсер / автоматизация ОПКВ

## Контекст

- Платформа **ОПКВ**: только **веб-UI**, **без API keys**.
- Пользователь вставляет **OpenQASM 2**, выбирает **эмулятор/backend**, получает **counts**.
- Цель учебная: прогонять H₂ VQE (4 кубита) параллельно локальному Qiskit.
- Fallback уже есть: `vqe_h2_opkv_export.py` + ручной UI + `vqe_h2_opkv_energy.py`.

## Цель автоматизации

Один вызов из Python:

```python
counts = submit_qasm(qasm_text: str, backend_name: str, shots: int = 4096) -> dict[str, int]
```

Backend names (из UI): `Ideal Emulator`, `Qiskit Aer Simulator IBM`, `IQC Yb+ Simulator RQC`, `Superconducting qubits`, `Atom MSU`, …

## Платформа

- **URL:** [https://opkv.quant-digital.ru](https://opkv.quant-digital.ru)
- **Оператор:** СП «Квант» / quant-digital.ru (Росatom ecosystem)
- **Вход:** форма *Authentification* (Login / Password / Sign in) — без API key
- **После login:** SPA с полем QASM и dropdown backend (см. скрин пользователя)

## Что исследовать есть ли скрытый REST/WebSocket за кнопкой «Запуск».
3. **Авторизация**: cookies / session после логина в браузере.
4. **Формат ответа**: JSON counts, таблица, текст — нормализовать в `{"0000": N, ...}`.
5. **Qiskit over opkv-java** — отдельная ветка (JVM bridge?), не путать с чистым QASM UI.

## Предпочтительный стек (на выбор агента)

| Подход | Плюсы | Минусы |
|--------|--------|--------|
| **Playwright** (headed/headless) | Устойчив к отсутствию API | Хрупко при смене UI |
| **Reverse-engineering XHR** | Быстро, стабильно если API есть | Может нарушать ToS |
| **Browser MCP (Cursor)** | Без отдельной установки | Нужна сессия пользователя |

## Deliverables

- `opkv/AUTOMATION_PLAN.md` — план и риски.
- `opkv/submit_qasm.py` — прототип `submit_qasm()` с TODO.
- `.env.example` ключи: `OPKV_BASE_URL`, `OPKV_SESSION_COOKIE` (опционально).
- Инструкция: как пользователю экспортировать HAR и передать агенту.

## Критерий успеха (MVP)

- Smoke: `smoke_hf_measure.qasm` → counts с **Ideal Emulator**.
- Energy: 5 файлов `group_XX.qasm` → один ⟨H_el⟩ через `vqe_h2_opkv_energy.py`.

## Не делать на первом этапе

- Полный VQE цикл в UI.
- Зависимость от IBM Runtime.
- Коммит cookies/secrets в git.

## Что пользователь может прислать агенту

1. **URL** страницы с QASM (можно без логина, если видна форма).
2. **HAR** (DevTools → Network → Export HAR) одного успешного запуска.
3. **Скрин** dropdown backend + поля shots (если есть).
4. **Пример counts** из UI (копипаст JSON/таблица).

---

*Файл для постановки задачи; дублирует запуск фонового агента в Cursor.*
