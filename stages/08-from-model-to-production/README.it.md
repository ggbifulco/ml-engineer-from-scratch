[ML Engineer from scratch](../../README.it.md)

# Modulo 8: Dal modello alla produzione

*Livello: Professionista.* Pipeline riproducibili, experiment tracking, un'API affidabile e controlli automatici a ogni modifica.

[English](README.md) · Italiano

## Lezioni

- **39. [Pipeline di training: dal notebook a un processo affidabile](39-ml-pipelines/README.it.md)** (140 min): Un modello va riaddestrato ogni mese, da qualcuno che non sei tu. Trasformi il notebook in sette passi che controllano i dati, si fermano se qualcosa non torna e pubblicano solo modelli migliori.
- **40. [Esperimenti: tenerne traccia e confrontarli bene](40-experiment-tracking/README.it.md)** (135 min): Dopo trenta prove nessuno ricorda quale fosse la migliore, né perché. Costruisci un registro, impari a cercare le impostazioni con metodo e a distinguere un miglioramento vero da un colpo di fortuna.
- **41. [Model serving: mettere un modello a disposizione di un'app](41-model-serving/README.it.md)** (145 min): Un modello salvato in un file non serve a nessuno. Costruisci un servizio che riceve richieste, rifiuta quelle sbagliate, prova una versione nuova senza rischi e torna indietro in pochi secondi.
- **42. [Training-serving skew: quando il modello vede dati diversi](42-training-serving-skew/README.it.md)** (135 min): Nel notebook il modello è ottimo, in produzione sbaglia. Il modello è lo stesso: sono cambiati i numeri che riceve. Impari da dove nascono le differenze e come scoprirle in un giorno.
- **43. [Docker e CI/CD: pubblicare senza rompere niente](43-docker-cicd/README.it.md)** (130 min): Un'app AI cambia ogni settimana: codice, prompt, modello. Impari a impacchettarla perché funzioni ovunque e a costruire una pipeline che ferma da sola le versioni peggiorate.

## Progetto: Un servizio di ML completo

Dai dati grezzi all'API in un container: un comando per il training, uno per il deploy e uno per il rollback.

Circa 18 ore. **Hai finito quando:**

- [ ] Se i dati sono corrotti, la pipeline si ferma con un messaggio chiaro
- [ ] Il cambio di versione non fa fallire nessuna richiesta
- [ ] Un controllo automatico confronta le feature offline e online
