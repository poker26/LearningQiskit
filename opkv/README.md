# ОПКВ — автоматизация (черновик)

Облачная платформа квантовых вычислений (ОПКВ): веб-форма OpenQASM 2, без публичного API key.

## Основной учебный путь (рекомендуется)

Из корня репозитория:

```bash
python vqe_h2_opkv_export.py --mode smoke
python vqe_h2_opkv_export.py --mode energy --variant uccsd
python vqe_h2_opkv_energy.py --manifest output/opkv_qasm/energy_uccsd/energy_manifest.json
```

## Прототип автоматизации

- План и разведка: [AUTOMATION_PLAN.md](AUTOMATION_PLAN.md)
- Код: [parser_prototype.py](parser_prototype.py)

```bash
python opkv/parser_prototype.py --help
python opkv/parser_prototype.py smoke --dry-run
```

Для Playwright (опционально):

```bash
pip install -r opkv/requirements-automation.txt
playwright install chromium
```

## Что нужно от пользователя для продолжения

1. URL платформы
2. Скрин формы QASM + backends
3. HAR одного успешного запуска
4. Пример counts из UI

Подробности — в [AUTOMATION_PLAN.md](AUTOMATION_PLAN.md), раздел 3.
