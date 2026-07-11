# ОПКВ — автоматизация (черновик)

Облачная платформа квантовых вычислений (ООО «СП «Квант»): **https://opkv.quant-digital.ru**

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
python opkv/parser_prototype.py smoke --dry-run
python opkv/parser_prototype.py login --username USER --password PASS
python opkv/parser_prototype.py submit --qasm-file output/opkv_qasm/smoke_hf_measure.qasm --client stub
```

Переменные окружения: см. `.env.example` (`OPKV_BASE_URL`, `OPKV_USERNAME`, `OPKV_ACCESS_TOKEN`).

## Smoke-отчёты для техподдержки

| Тест | Скрипт | Артеfactы |
|------|--------|-----------|
| Universal QASM (1 qubit) | `python vqe_h2_opkv_emulator_report.py` | `output/opkv_qasm/emulator_smoke_report.*` |
| QUBO / optimization (.npy) | `python vqe_h2_opkv_qubo_export.py` затем `python vqe_h2_opkv_qubo_report.py` | `output/opkv_qasm/qubo_smoke_report.*` |
| scipy vs SimBif (spin-glass) | `python vqe_h2_opkv_qubo_compare.py --num-variables 5 --seed 42` | `output/opkv_qasm/qubo_compare_report_seed*.md` |

Для Playwright (опционально):

```bash
pip install -r opkv/requirements-automation.txt
playwright install chromium
```

## Что нужно от пользователя для продолжения

1. ~~URL платформы~~ ✅ `https://opkv.quant-digital.ru`
2. Скрин формы QASM **после login** + dropdown backends
3. HAR одного успешного запуска smoke
4. Пример counts из UI (или `storage_state.json` для Playwright)

Подробности — в [AUTOMATION_PLAN.md](AUTOMATION_PLAN.md), раздел 3.
