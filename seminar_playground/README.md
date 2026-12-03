# MLP Playground — ЛР6, ЛР7 и ЛР8

Локальное учебное приложение на Streamlit. Главная страница ведёт в ЛР6, ЛР7, ЛР8 или справку; результаты живут в текущей браузерной сессии и экспортируются в JSON/ZIP.

## Запуск без Docker

macOS/Linux:

```bash
cd seminar_playground
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Windows PowerShell:

```powershell
cd seminar_playground
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Откройте http://127.0.0.1:8501.

## Docker: закрытый режим по умолчанию

```bash
cd seminar_playground
docker compose build
docker compose up -d
docker compose ps
curl -f http://127.0.0.1:8501/_stcore/health
docker compose down
```

`compose.yaml` публикует порт только на `127.0.0.1`. Образ работает без root, с read-only filesystem, tmpfs и лимитами ресурсов.

### Ubuntu VM → браузер физического компьютера

Оставьте закрытый compose-режим в VM и используйте SSH-туннель:

```bash
ssh -N -L 8501:127.0.0.1:8501 USER@VM_IP
```

Затем откройте http://127.0.0.1:8501 на физическом компьютере.

### Опциональный LAN/Tailscale override

`compose.lan.yaml` — только шаблон для доверенной сети. Он не содержит персональных IP по умолчанию. Перед запуском укажите фактические адреса интерфейсов:

```bash
LAN_BIND_IP=192.168.x.y TAILSCALE_BIND_IP=100.x.y.z \
  docker compose -f compose.yaml -f compose.lan.yaml up -d --build
```

Проверьте `ip -brief address` и `tailscale ip -4`. Доступ также зависит от firewall и Tailscale ACL. Не публикуйте сервис в интернет.

## Лаборатории

- **ЛР6 · Как обучается сеть** — четыре последовательных упражнения: один нейрон, градиентный спуск, живая MLP, диагностика.
- **ЛР7 · Как выбрать модель** — мастер из пяти этапов: данные, постановка, обучение, сравнение, Orange.
- **ЛР8 · Ассоциативная память** — три экрана: образы и сеть Хопфилда, восстановление из шума с экспериментами, исследования бассейнов/восстановления/робастности и экспорт. Отдельное NumPy-ядро `src/lab08_hopfield.py`, без backpropagation и без `Lab07Engine`.
- **Теория и справка** — Train/Test/Control, Loss, GF/BF, overfitting, Orange и сеть Хопфилда.

## Проверки

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

См. [STUDENT_GUIDE.md](STUDENT_GUIDE.md), [TEACHER_GUIDE.md](TEACHER_GUIDE.md), [UX_REVIEW.md](UX_REVIEW.md), [LAB07_IMPLEMENTATION_NOTES.md](LAB07_IMPLEMENTATION_NOTES.md), [STUDENT_GUIDE_LAB08.md](STUDENT_GUIDE_LAB08.md), [TEACHER_GUIDE_LAB08.md](TEACHER_GUIDE_LAB08.md), [LAB08_IMPLEMENTATION_NOTES.md](LAB08_IMPLEMENTATION_NOTES.md), [LAB08_ANSWERS.md](LAB08_ANSWERS.md).

## ЛР8: сеть Хопфилда

Маршрут: «Образы и сеть» → «Восстановление и эксперименты» → «Исследование свойств и отчёт».
Выберите 1/3/7 образов, нажмите «Сформировать память», затем шумовой вход и
«Восстановить до устойчивости». Сохранённые эксперименты не исчезают при смене K,
шума, порядка или экрана; «Новый эксперимент» сбрасывает только текущий прогон.
ZIP на экране 3/3 содержит CSV для Orange, JSON истории, `report.md`,
`README_ORANGE.md` и PNG. Orange не обучает сеть Хопфилда: он визуализирует
готовые CSV.

Пределы: N ≤ 256 (в интерфейсе 4×4/5×5/7×7), K ∈ {1,3,7}, Monte Carlo до 5000
стартов, полный перебор 2^N только при N≤16, 100 обходов по умолчанию, размер
ZIP/истории ограничен. Исходный `lab8.doc`/`hopfield.rar`/PDF в среде
отсутствуют; демонстрационные образы — собственный учебный набор, а не вариант
преподавателя.

## ЛР7: сравнение моделей

Маршрут: «Данные и постановка» → «Эксперименты» → «Выводы и Orange». Зафиксируйте Train/Test/Control и признаки, обучите и сохраните А, нажмите «Новый эксперимент», обучите и сохраните Б. История привязана к данным и не очищается при смене архитектуры. По Test выберите сохранённую модель, зафиксируйте её и только затем откройте Control. На последнем экране одна кнопка скачивает ZIP с CSV, JSON исследования и инструкцией Orange; без сохранённого архива история браузерной сессии может исчезнуть.
