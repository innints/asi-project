# api/ — usługa predykcji

> Sprint 4: kontrakt startowy. Implementację przygotowuje zespół.

Pliki, które powstaną w Sprincie 4 (dokładny podział doprecyzuje zespół):

| Plik | Rola i kontrakt |
|---|---|
| aplikacja | `/healthz` (status, wersja modelu, tryb persistence) i `/predict` (etykieta, prawdopodobieństwo klasy pozytywnej, wersja modelu); model wczytywany raz; input normalization na wejściu |
| schematy | schemat Pydantic żądania i odpowiedzi — kontrakt projektuje zespół |
| ustawienia | konfiguracja z env (pydantic-settings z `env_file`) i prosty token dostępu do usługi `API_KEY` |
| repository | persistence z trybami `sql` i `disabled`; zapis rekordu predykcji |

Kolejne sprinty: S5 — ten sam kod z Postgresem w compose; S6 — `API_KEY` z Secret Managera
i jawny tryb `disabled` w Cloud Run bez zewnętrznej bazy. Testy API: `tests/api/`.

## Pre-flight i uruchomienie

Zależności API oraz testów HTTP:

```bash
python -m pip install -r requirements/preflight-s4.txt -c constraints.txt
python -m pip install --no-deps -e .
python -m pip check
```

Plik `preflight-s4.txt` zawiera FastAPI, Uvicorn, SQLAlchemy, `pydantic-settings`
i HTTPX do testów. **Nie zawiera biblioteki potrzebnej do wczytania każdego możliwego
modelu produkcyjnego**: zależności konkretnego modelu muszą być zgodne z `metadata.json`
ze Sprintu 3 i uwzględnione również w obrazie Dockera.

Po zaimplementowaniu aplikacji zespół uruchamia Uvicorn na porcie ustawianym przez
`PORT` oraz wykonuje wspólny smoke test opisany w `SPRINT_4.md`. Nazwę modułu
aplikacji ustala zespół; scaffold nie zawiera gotowego `app.py`.

## Konfiguracja

Skopiuj `.env.example` do `.env` w katalogu głównym repozytorium. Zmienne środowiskowe
mają pierwszeństwo przed wartościami z `.env`.

| Zmienna | Znaczenie |
|---|---|
| `API_KEY` | Klucz dostępu do predykcji. Ustaw własną wartość w lokalnym `.env`. |
| `MODEL_PATH` | Ścieżka do katalogu z pakietem modelu. |
| `MODEL_VERSION` | Wersja zwracana przez API. Wartość `unknown` wybiera `git_sha` z metadanych. |
| `PERSISTENCE_MODE` | `disabled` lub `sql`. |
| `DATABASE_URL` | Adres bazy używany w trybie `sql`. |
| `PORT` | Port usługi przekazywany do polecenia uruchamiającego Uvicorn. |

Podaj klucz w nagłówku `X-API-Key` przy `POST /predict`. Brak klucza lub błędna
wartość zwraca `401`. `GET /healthz` jest publiczny.

W trybie `sql` aplikacja przy starcie tworzy przez SQLAlchemy tabelę `predictions`
w bazie wskazanej przez `DATABASE_URL`. Katalog nadrzędny pliku SQLite musi istnieć.
Rekord zawiera czas zapisu w UTC, znormalizowane cechy, etykietę,
prawdopodobieństwo klasy pozytywnej i wersję modelu. W trybie `disabled` API działa
bez otwierania bazy.

## Minimalny zakres weryfikacji

- `/healthz`: działa bez tokenu; zawiera status, wersję modelu, tryb persistence.
- `/predict`: poprawny token, odpowiedź z etykietą, probability i wersją modelu;
  błędne dane → 422, brak/zły token → 401.
- Model ładowany raz, a normalizacja wejścia wykonywana przed inferencją.
- `sql`: poprawna predykcja zapisuje rekord przez repository do SQLite.
- `disabled`: identyczna predykcja nie tworzy zapisu.
- Log: jedna linia JSON na predykcję bez ujawniania sekretów.
- Przed demo: test na **rzeczywistym modelu w kontenerze**, nie tylko na mocku.

W CI testujemy logikę API bez W&B online, bez treningu AutoGluona i bez
prawdziwego artefaktu. Nie zastępuje to lokalnego smoke testu produkcyjnego modelu.
