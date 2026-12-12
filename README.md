# ab-test-marketing

Скил для Claude и Codex: ведёт маркетингового аналитика через один A/B-тест (discovery → гипотеза → дизайн → результаты) точными вопросами с пояснением «Зачем» и считает всё кодом с проверенными формулами.

Основан на скиле ab-test-guide: сохранён поэтапный диалог, бюджет вопросов, режим обучения и каталог ловушек. Добавлено:

| Что | Функции |
| --- | --- |
| Непрерывные метрики (выручка на пользователя) | `welch_test`, `bootstrap_test`, `bayes_means`, `sample_size_means`, `mde_means` |
| Метрики-отношения: ROAS, CPA, средний чек, CTR, конверсия сессий | `ratio_delta_test` (дельта-метод), `bootstrap_ratio_test`, `cpa_test`, `sample_size_ratio` |
| Уменьшение дисперсии с подсказкой, какой метод подходит | `cuped_test`, `cupac_test`, `lin_test`, `post_stratification_test`, `compare_adjustments` |
| Множественные сравнения | `adjust_pvalues` (Бонферрони, Холм, BH, BY), `segment_effects` (с тестом неоднородности) |
| Постепенная раскатка | `sample_size_noninferiority_props`, `noninferiority_two_props`, `noninferiority_test` (тест «не хуже» с неравным сплитом), SRM по плановым долям этапов |
| Последовательные тесты | `msprt_sequence` (always-valid p и интервалы), `gsd_boundaries`, `gsd_sample_inflation` |
| Грязные данные | `data_quality_report` (пропавшие дни, провалы, несимметричные сбои трекинга), `mature_units` (лаг MQL и оплат), `balance_check`, `winsorize`, `post_click_cpa`; функции падают с понятной ошибкой на пропусках вместо тихих NaN |
| Методология интерпретации | правила решений по интервалу, типовые ошибки, сверка с дашбордом, шаблоны сообщений |
| Маркетинг | рандомизированные тесты посадочных и форм, тесты в рекламных кабинетах (divergent delivery), B2B-лиды и лаг до MQL |

Когда брать его, а когда ab-test-guide: ab-test-guide достаточно для продуктовых тестов с бинарной метрикой. Этот скил — для рекламы, лидов, выручки и ROAS, подглядывания по ходу теста, нескольких метрик и вариантов.

## Пример запроса

> Делим Google Ads трафик после клика между двумя посадочными 50/50. В A купили 300 из 10 000 пользователей, в B — 360 из 10 000. Расход по вариантам €6 000 и €6 600. Посчитай конверсию и CPA, покажи доверительный интервал там, где позволяют данные.

Что должен ответить скил: конверсия 3,00% → 3,60% (+0,60 п. п., 95% ДИ примерно +0,10…+1,10 п. п.). Расход на назначенного пользователя различается на 10%, а при сплите после клика он должен совпадать — сначала проверить назначение и атрибуцию расходов (`post_click_cpa` ставит флаг). При честном назначении CPA через общий CPC: €21,00 → €17,50 (−16,7%, ДИ −28%…−3%); наблюдаемые −8,3% занижены перекосом расходов.

## Установка

Собрать архивы: `python build.py` → папка `dist/`.

**Claude.ai / Claude Desktop.** Настройки → Capabilities → Skills → Upload skill → `dist/ab-test-marketing-claude.zip`.

**Claude Code.**
- как плагин: `/plugin marketplace add ttyupina109-debug/ab-test-marketing`, затем `/plugin install ab-test-marketing@ab-test-marketing`;
- или скопировать папку `skills/ab-test-marketing` в `~/.claude/skills/`.

**Codex.** Скопировать папку `skills/ab-test-marketing` в `~/.agents/skills/` (для всех проектов) или в `.agents/skills/` внутри репозитория. Либо попросить встроенный `$skill-installer` установить скил из этого репозитория по пути `skills/ab-test-marketing`. Файл `agents/openai.yaml` задаёт название и описание в интерфейсе Codex; Claude его игнорирует.

Для расчётов нужен Python с `numpy` и `scipy`; для CUPAC желательно `scikit-learn` (без него — линейная модель).

## Проверка формул

`python tests/test_stats_tools.py` — проверки: сверка со `scipy` и `statsmodels` (Welch, z-тест, выборка, поправки, регрессия Лина с HC2, ANCOVA), опубликованные границы O'Brien–Fleming, и симуляции (покрытие интервалов дельта-метода и CUPAC в A/A, мощность расчёта выборки для отношений, ошибка I рода mSPRT при 30 подглядываниях против ~29% у наивного подглядывания, общий α групповых дизайнов) и стресс-сценарии на грязных данных: сбой трекинга в одной группе на 3 дня, общий провал трафика и пропавший день, одна огромная сделка, 40% пользователей без истории для CUPED, лаг MQL, перекос расходов при сплите после клика, редкие конверсии в mSPRT, холдаут 10%, плохие входные данные. Тесты запускаются в GitHub Actions на каждый push.

## Структура

```
skills/ab-test-marketing/
  SKILL.md                     # инструкции (общие для Claude и Codex)
  agents/openai.yaml           # метаданные для Codex
  references/                  # stats, interpretation, marketing-experiments, data-checks, pipeline
  scripts/stats_tools.py       # все расчёты
  templates/                   # бриф, карточка гипотезы, дизайн, отчёт
tests/test_stats_tools.py
build.py                       # zip для Claude и Codex
.claude-plugin/                # плагин и маркетплейс для Claude Code
```

Источники и лицензии — в [NOTICE.md](NOTICE.md).
