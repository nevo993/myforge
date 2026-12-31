# MyForge Neo — automatyczny deployment na Vast.ai

## Instalacja paczki

1. Wypakuj wszystkie pliki ZIP **bezpośrednio do głównego folderu `myforge`**, obok `webui.py` i `webui.sh`. Potwierdź nadpisanie `launch.py`. Jeżeli od ostatniego commitu zmieniałeś lokalnie `launch.py`, zabezpiecz najpierw swoją wersję. Paczka utrzymuje treść launchera z repozytorium nevo993/myforge widoczną przy commicie 9b92cdf, dodając jedynie wywołanie downloadera.
2. W Git Bash, w folderze myforge, wykonaj:

```bash
git add launch.py download_default_models.py vast-start.sh vast-onstart.sh README-VAST.md
git commit -m "Add MyForge automatic models and Vast deployment"
git push
```

3. Na Vast.ai: https://cloud.vast.ai/templates/ sklonuj/zmodyfikuj szablon PyTorch, nazwij go **MyForge Neo**. Wybierz Jupyter + SSH, port 7860, odpowiednią kartę GPU i dysk (proponowane minimum 60 GB; rzeczywisty rozmiar zależy od modeli i zależności). Przy domyślnej instalacji Forge używa PyTorch 2.15.0+cu134 — dobierz obsługujący go sterownik GPU. Jeżeli nie jest dostępny, dobierz kompatybilny `TORCH_COMMAND` do konkretnego GPU/sterownika, zamiast wyłączać test CUDA.
4. Otwórz `vast-onstart.sh` w edytorze i skopiuj **całą treść** do pola **On-start Script**. Nie wpisuj tylko nazwy pliku, bo przed sklonowaniem repozytorium skryptu nie będzie w kontenerze.
5. Zapisz template i wynajmij instancję. Skrypt sam klonuje/aktualizuje repo, uruchamia instalację i Forge.

## Hasła i dostęp

- `FORGE_AUTH` (opcjonalna prywatna zmienna środowiskowa): `login:haslo`. Chroni UI i API. Użyj własnego silnego hasła. Bez tej zmiennej skrypt wygeneruje losowe dane logowania dla instancji; odczytaj je przez SSH/Jupyter Terminal: `cat ~/.config/myforge/forge-auth`.
- `HF_TOKEN`: ustaw jako prywatną zmienną środowiskową, jeśli repo modeli `Nevo399/pepega` jest prywatne lub wymaga dostępu. Token musi mieć uprawnienia odczytu. Nigdy nie zapisuj go w repozytorium ani w publicznym szablonie.
- Port 7860 jest dostępny przez przypisane mapowanie Vast, niekoniecznie pod tym samym numerem portu zewnętrznego. Najlepiej otwórz go przez bezpieczny HTTPS Instance Portal/tunel.
- Jeśli korzystasz z API, uwierzytelnij je tymi samymi danymi.

## Modele

Domyślny checkpoint: `models/Stable-diffusion/oneObsession_v24.safetensors`.

LoRA: `models/Lora/bartolomeobari-000035.safetensors`.

Downloader uruchamia się także przy zwykłym starcie Forge na Windowsie. Wykorzystuje ścieżkę `models_path` Forge (uwzględnia `--data-dir` i `--model-ref`) i nie pobiera ponownie istniejących prawidłowych plików. Na czystym wdrożeniu wskazany checkpoint jest jedynym checkpointem; skrypt nie wymusza zmiany modelu na już skonfigurowanym środowisku zawierającym inne checkpointy. LoRA jest dostępna do wyboru, nie jest automatycznie nakładana na każdy prompt.

Jeżeli chcesz tymczasowo wyłączyć pobieranie, ustaw `MYFORGE_SKIP_DEFAULT_MODELS=1`. Nie przesyłaj plików wag modelu do GitHuba.

## Diagnostyka

```bash
tail -f /var/log/portal/myforge-bootstrap.log
tail -f /var/log/portal/myforge.log
nvidia-smi
```

Kolejne świeże instancje pobiorą aktualny `main` oraz brakujące modele. Na tej samej instancji skrypt zachowa venv i prawidłowe pliki modeli. Nie używa `git reset --hard` ani nie kasuje istniejących modeli.

Sprawdzono składnię Pythona i Bash oraz zachowanie downloadera na testowych atrapach. Nie wykonano prawdziwego płatnego deployu GPU ani pobrania wskazanych wag, więc dostęp do repozytorium Hugging Face oraz zgodność sterownika i CUDA trzeba zweryfikować podczas pierwszego uruchomienia.
