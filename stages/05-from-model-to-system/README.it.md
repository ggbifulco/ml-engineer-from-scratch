[ML Engineer from scratch](../../README.it.md)

# Modulo 5: Dal modello alla produzione

Pipeline riproducibili, experiment tracking e un'API affidabile.

[English](README.md) · Italiano

## Lezioni

- **19. [Dal notebook alla pipeline](19-ml-pipelines/README.it.md)** (65 min): Step riproducibili, dati validati e un solo artefatto da portare in produzione.
- **20. [Experiment tracking e confronti affidabili](20-experiment-tracking/README.it.md)** (55 min): Tracciare le prove, cercare gli iperparametri e confrontare i modelli tenendo conto dell'incertezza.
- **21. [Esporre un modello con un'API](21-model-serving/README.it.md)** (70 min): Schemi, test, container e deploy da cui si può sempre tornare indietro.
- **22. [Training-serving skew: quando offline e produzione non coincidono](22-training-serving-skew/README.it.md)** (60 min): Una sola definizione per ogni feature, calcolata con i dati disponibili in quel momento.

## Progetto: Un servizio di ML completo

Dai dati grezzi all'API in un container: un comando per il training, uno per il deploy e uno per il rollback.

Circa 18 ore. **Hai finito quando:**

- [ ] Se i dati sono corrotti, la pipeline si ferma con un messaggio chiaro
- [ ] Il cambio di versione non fa fallire nessuna richiesta
- [ ] Un controllo automatico confronta le feature offline e online
