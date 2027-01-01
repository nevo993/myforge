# MyForge Neo — Vast.ai, poprawka v2

## Instalacja (Windows / GitHub)

Paczka aktualizuje poprzednią paczkę MyForge-VastAI-Patch. Zachowuje już działające `launch.py` i `download_default_models.py`; nie wymienia ich ani oryginalnego `requirements.txt` Forge'a.

1. Wypakuj ZIP bezpośrednio do głównego folderu `myforge`, obok `launch.py` i `webui.sh`. Zezwól na nadpisanie `vast-start.sh`, `vast-onstart.sh` oraz tej instrukcji. Nowy plik `requirements-myforge.txt` zawiera zależności rozszerzeń dla Vast.
2. W Git Bash w tym folderze wykonaj:

```bash
git add vast-start.sh vast-onstart.sh requirements-myforge.txt README-VAST.md
git commit -m "Fix Vast startup, Share, extension dependencies and PyTorch attention"
git push
```

3. Edytuj swój prywatny szablon Vast.ai. Skopiuj **całą treść** nowego `vast-onstart.sh` do pola **On-start Script**. Nie zostawiaj poprzednich dopisków `--xformers --sage --flash` w polu ani w `COMMANDLINE_ARGS`. Skrypt z repozytorium sam wybiera poprawne argumenty. Port 7860 oraz Jupyter + SSH pozostają bez zmian. Zapisz szablon i wybierz go dla nowych instancji.
4. Zmień dotychczasowe hasło do publicznego Forge'a (było widoczne w przesłanych logach). Ustaw nową, prywatną zmienną `FORGE_AUTH` w formacie `login:haslo`. Nie wpisuj jej do GitHuba ani publicznego szablonu. Jeśli zmienna nie jest ustawiona, launcher generuje silne losowe dane logowania; odczytaj je prywatnie w terminalu: `cat ~/.config/myforge/forge-auth`.

## Co zostało zmienione

- Obie zmienne alokatora PyTorch CUDA są ustawiane **przed importem PyTorch**. Zachowana jest flaga `--cuda-malloc`. Wcześniejszy ręczny start z tymi zmiennymi zadziałał na RTX 3090.
- `python-dotenv` i `pillow-avif-plugin` są instalowane automatycznie w venv przy każdym starcie, jeżeli ich brakuje. Własny plik wymagań nie zastępuje wymagań upstream. Dotyczy startu przez `vast-start.sh`, nie zwykłego launchera Windows.
- `--share` jest włączone domyślnie. Forge tworzy publiczny link Gradio, pozostawiając ochronę hasłem UI i API.
- Natywne PyTorch Attention jest domyślne: benchmark samego Attention na RTX 3090 wskazał przewagę nad XFormers w trzech z czterech testów. Wyłączone są alternatywne backends, nawet jeżeli zostały zainstalowane wcześniej.
- Log startowy z pełną linią argumentów CLI (w tym hasłami) jest maskowany w skrypcie Vast. To nie jest pełna redakcja wszystkich możliwych logów; wciąż nie publikuj logów i adresów publicznych bez sprawdzenia. Żadne hasło nie jest zawarte w paczce.
- Automatyczne pobieranie checkpointu `oneObsession_v24.safetensors` oraz LoRA `bartolomeobari-000035.safetensors` pozostaje bez zmian. Na wcześniejszej instancji obydwa pliki zostały pobrane i poprawnie wykryte przez Forge.

## Zmienne opcjonalne (prywatny szablon Vast)

| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `MYFORGE_ATTENTION` | `pytorch` | alternatywnie `xformers`, `flash`, `sage` (instalacja automatyczna, zgodność zależy od GPU i PyTorch) |
| `FORGE_SHARE` | `1` | `0` wyłącza publiczny link Gradio; dostęp dalej przez Vast Portal/port |
| `FORGE_AUTH` | generowane losowo | własne `login:haslo` |
| `HF_TOKEN` | brak | token odczytu tylko jeśli modele HF są prywatne lub wymagają dostępu |
| `FORGE_PORT` | `7860` | port WebUI |

## Diagnostyka

```bash
tail -f /var/log/portal/myforge-bootstrap.log
tail -f /var/log/portal/myforge.log
grep -i 'Using.*Attention' /var/log/portal/myforge.log
```

Po zakończeniu startu szukaj `Running on public URL: https://...gradio.live` oraz `Using PyTorch Cross Attention`. Jeżeli Gradio nie jest w stanie utworzyć linku, użyj tunelu Vast Instance Portal do `http://localhost:7860`.

Jeżeli chcesz ręcznie uruchomić nowy launcher na obecnej instancji po `git pull --ff-only`, zatrzymaj poprzedni proces Forge; bez ponownego pobrania modeli:

```bash
cd /workspace/myforge
pkill -TERM -f '^/workspace/myforge/venv/bin/python launch\.py' || true
nohup bash vast-start.sh > /var/log/portal/myforge.log 2>&1 </dev/null &
tail -f /var/log/portal/myforge.log
```

Naciśnij Ctrl+C, aby wyjść z `tail -f` przed wpisywaniem następnych poleceń. Przy ręcznym starcie pamiętaj o nowych prywatnych danych logowania.

**Status testów:** poprzednie wersje poprawki CUDA, Share, pobrania modeli i brakujących zależności były użyte na RTX 3090. Nowy komplet skryptów sprawdzono statycznie i przy użyciu atrap środowiska; nie wykonano pełnego świeżego płatnego deployu z tą paczką. Publiczny link Share zależy od usługi Gradio. Limit 270 W należy do ustawień hosta i nie jest zmieniany przez paczkę.
