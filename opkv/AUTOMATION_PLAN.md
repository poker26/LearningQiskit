# План автоматизации ОПКВ (облачная платформа квантовых вычислений)

Документ для репозитория `qiskit-ibm-lab`: H₂ VQE, 4 кубита, ручной путь через OpenQASM 2.

---

## 1. Результаты поиска в открытых источниках

### 1.1. Что такое «ОПКВ»

**ОПКВ** — аббревиатура «**О**блачная **П**латформа **К**вантовых **В**ычислений» (термин дорожной карты РФ по квантовым вычислениям, курируемой Росатомом). Это **класс платформ**, а не одно конкретное имя продукта.

В репозитории под «ОПКВ» понимается **веб-интерфейс ООО «СП «Квант»** (Росатом / [quant-digital.ru](https://quant-digital.ru/)):

- **URL:** [https://opkv.quant-digital.ru](https://opkv.quant-digital.ru)
- **Поддержка:** opkv-support@quant-digital.ru
- OpenQASM 2, dropdown backends (Ideal Emulator, IQC Yb+ RQC, Atom MSU, …)
- Публичной документации REST API нет; endpoint'ы восстановлены из JS-бандла SPA

### 1.2. Связанные российские платформы (не идентичны вашей ОПКВ)

| Платформа | URL / docs | API | QASM | Примечание |
|-----------|------------|-----|------|------------|
| **QBoard** (РКЦ) | [qboard.tech](https://qboard.tech), [qml.rqc.ru](https://qml.rqc.ru/products/qboard) | SDK, веб | через SDK | Оптимизация, не «вставь QASM в форму» |
| **Bauman Octillion** | [octillion.bmstu.ru](https://octillion.bmstu.ru), [docs.octillion.bmstu.ru](https://docs.octillion.bmstu.ru/) | **API-токен** в ЛК | Qiskit + QASM | Другой продукт; есть `client.remote(backend=...)` |
| **ЦКТ МГУ** | [quantum.msu.ru](https://quantum.msu.ru) | облачный доступ (развивается) | Quil (не QASM в первую очередь) | Atom MSU — нейтральные атомы Rb |
| **ООО «СП «Квант» / ОПКВ** | [opkv.quant-digital.ru](https://opkv.quant-digital.ru), [quant-digital.ru](https://quant-digital.ru/) | JWT `POST /api/v1/token/` | OpenQASM в UI (`/circuits`) | **Целевая платформа репозитория** |

Backend-имена из вашего контекста сопоставляются с **агрегатором** нескольких российских QPU/эмуляторов:

- **IQC Yb+** — ионный процессор на ¹⁷¹Yb⁺ (РКЦ / ФИАН / MIPT KRF)
- **IQC Ca+** — ионный процессор на кальции (упоминается в новостях Квантового проекта)
- **Atom MSU** — нейтральные атомы Rb, ЦКТ МГУ
- **SpinQ Triangulum** — 3-кубитный NMR desktop (МИРЭА и др.)
- **Superconducting qubits** — сверхпроводящие процессоры (Bauman Octillion, Росатом и др.)
- **Ideal Emulator / Qiskit Aer Simulator IBM** — идеальный или Aer-эмулятор внутри платформы
- **Qiskit over opkv-java** — вероятно backend на **Java-стеке** (см. ниже)

### 1.3. quantum4j и opkv-java

| Источник | Находка |
|----------|---------|
| [quantum4j/quantum4j](https://github.com/quantum4j/quantum4j) | JVM SDK: circuit API, statevector simulator, **OpenQASM 2 import/export**, pluggable backends |
| [quantum4j.com](http://quantum4j.com/) | Enterprise-слой (Dirac Systems), не облако ОПКВ |
| **`opkv-java`** | **Нет публичных репозиториев, issues, REST-документации.** Вероятно внутренний сервис платформы: Spring Boot + Quantum4J, исполнение QASM на JVM. |

Вывод: **quantum4j — библиотека**, а не URL платформы. Строка «Qiskit over opkv-java» в dropdown — маркер **одного из backend-адаптеров** агрегатора, а не отдельный продукт с публичным API.

### 1.4. REST / скрытые API

Публичной документации нет, но **JS-бандл SPA** (`/assets/index-*.js`) содержит:

| Находка | Значение |
|---------|----------|
| База API | `https://opkv.quant-digital.ru/api/v1` |
| Login | `POST /api/v1/token/` body: `{username, password, remember_me}` |
| Refresh | `POST /api/v1/token/refresh/` |
| Профиль | `GET /api/v1/me/` |
| Токен | `access` в ответе → `localStorage.access`, header `Authorization: Bearer …` |
| Маршруты UI | `/auth/sign-in`, `/circuits/:id/:action?`, `/backends`, `/emulators`, `/tasks/...` |
| Backends | `GET /api/v1/services/` |
| Запуск | `POST /api/v1/files/{uid}/start/`, `POST /api/v1/tiles/start/` |
| Transpile | `POST /api/v1/files/{uid}/transpile/` body `{service_uid}` |
| **Counts** | `GET /api/v1/tasks/{uid}/results/` |

`POST /api/v1/token/` без учётки отвечает `403` JSON — endpoint доступен (GET на `/api/v1` может отдавать 404 от nginx).

---

## 2. Архитектура автоматизации

### 2.1. Сравнение подходов

| Подход | Плюсы | Минусы | Когда выбирать |
|--------|-------|--------|----------------|
| **Playwright / Selenium** | Работает без документации API; повторяет действия пользователя | Хрупко при смене UI; медленно; нужна auth | Нет стабильного REST; разовые учебные прогоны |
| **Reverse-engineering HTTP (requests/httpx)** | Быстро, headless, легко в CI | Ломается при смене API; CSRF/JWT; может нарушать ToS | После HAR: нашли стабильный JSON API |
| **Browser MCP (Cursor IDE)** | Удобно для разведки и одного прогона | Не библиотека для пайплайна; ручной запуск из IDE | Разведка селекторов, скриншоты, первый HAR |
| **Ручной путь (текущий)** | Надёжно, прозрачно, без ToS-рисков | 5× копипаста counts на группу VQE | **Рекомендуется для учебного VQE** |

### 2.2. Рекомендуемая стратегия (два уровня)

```
┌─────────────────────────────────────────────────────────────┐
│  vqe_h2_opkv_export.py  →  group_XX.qasm (5 файлов)         │
└──────────────────────────────┬──────────────────────────────┘
                               │
         ┌─────────────────────┴─────────────────────┐
         ▼                                           ▼
┌─────────────────────┐                   ┌─────────────────────┐
│ Уровень A (основной)│                   │ Уровень B (опцион.) │
│ Ручной UI           │                   │ opkv/parser_        │
│ counts → JSON       │                   │ prototype.py        │
└──────────┬──────────┘                   └──────────┬──────────┘
           │                                         │
           └─────────────────┬───────────────────────┘
                             ▼
              vqe_h2_opkv_energy.py → ⟨H_el⟩
```

**Уровень B** — сначала **Playwright для разведки**, затем при наличии стабильного API — **`HttpOpkvClient`** поверх `httpx`.

### 2.3. Поток автоматизации (целевой)

1. **Аутентификация:** форма login → session cookie (`JSESSIONID`, `session`, `access_token` в localStorage). Сохранение в `opkv/.session/` (gitignore).
2. **Submit:** textarea QASM → select backend → shots → кнопка Run.
3. **Poll:** дождаться results (DOM или API polling).
4. **Parse counts:** JSON из ответа или таблица в UI → `dict[str, int]`.
5. **Нормализация:** порядок бит (endian), пробелы в bitstring — см. `vqe_h2_opkv_energy.py`.

Интерфейс Python (см. `parser_prototype.py`):

```python
counts = client.submit_qasm(qasm_text, backend="Ideal Emulator", shots=4096)
```

### 2.4. Аутентификация без API key

| Механизм | Действие |
|----------|----------|
| Cookie session | Login once → `storage_state.json` (Playwright) |
| Bearer JWT | Login → env `OPKV_ACCESS_TOKEN` или `--bearer-token` |
| SSO / captcha | Автоматизация блокируется → только ручной путь |

---

## 3. Платформа и что ещё нужно для парсера

**URL (подтверждён):** [https://opkv.quant-digital.ru](https://opkv.quant-digital.ru)

Стартовая страница — **форма входа** (*Authentification*: Login, Password, Sign in). QASM-редактор — **после авторизации** (SPA, маршрут уточнить по HAR или URL после login).

Минимальный набор для автоматизации:

1. ~~Базовый URL~~ ✅
2. **Скриншот** страницы с QASM **после login** (dropdown backends, shots, Run, results).
3. **HAR export** одного успешного прогона smoke (`smoke_hf_measure.qasm`, Ideal Emulator).
4. **Пример counts** из UI (формат ключей bitstring).
5. **Playwright `storage_state.json`** после ручного login (рекомендуется вместо пароля в .env).

Файлы класть в `opkv/samples/` (не коммитить секреты).

---

## 4. Риски

| Риск | Вероятность | Митигация |
|------|-------------|-----------|
| Хрупкость UI (селекторы) | Высокая | Ручной fallback; версионировать селекторы |
| Нет документации / смена API | Высокая | HAR-first; не завязать VQE на автomation |
| ToS запрещает ботов | Средняя | Уточнить у оператора; учебные low-rate прогоны |
| Captcha / 2FA | Средняя | Только ручной login + сохранение session |
| Rate limits / очередь | Средняя | Начинать с Ideal Emulator; backoff |
| Endianness counts | Высокая | Smoke-тест + документировать в manifest |
| 4 кубита vs backend ≤3 (SpinQ) | — | Для VQE использовать эмуляторы ≥4 qubits |

---

## 5. Fallback (рекомендуется для учебных целей)

```bash
python vqe_h2_opkv_export.py --mode smoke
python vqe_h2_opkv_export.py --mode energy --variant uccsd
# … ручной UI …
python vqe_h2_opkv_energy.py --manifest output/opkv_qasm/energy_uccsd/energy_manifest.json
```

Автоматизация имеет смысл для **массовых прогонов** или **CI**, не для первого знакомства с VQE.

---

## 6. Следующие шаги (инженерные)

1. ~~Получить URL~~ — **https://opkv.quant-digital.ru**
2. Разобрать HAR: upload QASM → start → `/tasks/{uid}/results/`.
3. Если REST стабилен — реализовать `HttpOpkvClient` в `parser_prototype.py`.
4. Иначе — заполнить TODO в `PlaywrightOpkvClient` (селекторы из скрина).
5. Прогнать smoke QASM, сверить counts с ручным прогоном.
6. Обёртка `opkv/run_energy_groups.py`: цикл по `energy_manifest.json` → обновление `group_XX_counts.json`.
7. Опционально: `playwright` в отдельном `opkv/requirements-automation.txt`.

---

## 7. Рекомендация: автоматизация vs ручной путь

| Критерий | Ручной путь | Автоматизация |
|----------|-------------|---------------|
| Учебная ценность (понимание VQE) | ✅ Высокая | ⚠️ Отвлекает на UI/API |
| Время на 5 групп × 1 анзац | ~15–30 мин | ~0 после настройки |
| Надёжность без URL/HAR | ✅ | ❌ |
| Поддержка | Нулевая | Постоянная при смене UI |

**Вывод:** для **учебного репозитория H₂ VQE** — **основной путь ручной**. Прототип в `opkv/` готов к доработке после HAR (URL и API auth уже известны).

---

## 8. Файлы в этой папке

| Файл | Назначение |
|------|------------|
| `AUTOMATION_PLAN.md` | Этот документ |
| `README.md` | Краткая навигация |
| `parser_prototype.py` | Каркас `submit_qasm()` |
| `.gitignore` | Исключить session/cookies/HAR с секретами |
