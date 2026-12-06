"""Проверка опубликованного приложения (шаг 5.2): отвечает ли сервер и как быстро.

  python validation/check_deploy.py https://<адрес>.streamlit.app

Запрашивает главную страницу и служебную проверку Streamlit `_stcore/health` (на Community Cloud приложение может
отдаваться и по пути `/~/+/`, поэтому пробуются оба варианта). Уснувшее приложение (нет посетителей 12 часов)
отдаёт страницу с кнопкой пробуждения — это отмечается отдельно, разбудить его можно, открыв адрес в браузере.
Работу страниц (расчёты, N-1) скрипт не проверяет — это делается в браузере и записывается в журнал.
Отчёт — validation/check_deploy_report.md; код выхода 1, если сервер не ответил «ok».
"""
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "check_deploy_report.md"
UA = {"User-Agent": "check-deploy/1.0"}


def get(url: str, timeout: float = 60) -> tuple[int | None, str, float]:
    t = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
            return r.status, r.read(200_000).decode("utf-8", "replace"), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, "", time.time() - t
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return None, repr(e), time.time() - t


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__)
        return 2
    base = args[0].rstrip("/")
    out = [f"# Проверка опубликованного приложения", "", f"- адрес: {base}",
           f"- время проверки: {datetime.now():%d.%m.%Y %H:%M} (часы этого компьютера)"]
    code, body, dt = get(base + "/")
    asleep = "zzz" in body.lower() or "get this app back up" in body.lower()
    out.append(f"- главная страница: код {code}, {dt:.1f} с" + (" — **приложение спит**, разбудите в браузере"
                                                                  if asleep else ""))
    ok = False
    for path in ("/_stcore/health", "/~/+/_stcore/health"):
        c, b, t = get(base + path)
        out.append(f"- `{path}`: код {c}, ответ {b.strip()[:20]!r}, {t:.1f} с")
        ok = ok or (c == 200 and b.strip() == "ok")
    out.append(f"- итог: {'сервер отвечает' if ok else 'НЕТ ОТВЕТА «ok»'}")
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
