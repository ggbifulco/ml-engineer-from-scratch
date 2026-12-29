[ML Engineer from scratch](../../README.it.md)

# Modulo 6: Modelli di linguaggio e raccomandazioni

*Livello: Professionista.* Adattare un modello già addestrato ai tuoi testi, cavarsela con poche etichette, misurare le sue risposte e consigliare la cosa giusta alla persona giusta.

[English](README.md) · Italiano

## Lezioni

- **32. [Fine-tuning di un transformer con Hugging Face](32-finetuning-transformers/README.it.md)** (145 min): Hai 40 messaggi etichettati e cinque categorie. Partendo da zero un modello ne azzecca 39 su 100, partendo da uno che ha già letto migliaia di testi arriva a 96. Costruisci tutto il percorso, poi lo rifai con Hugging Face.
- **33. [Imparare con pochi dati etichettati](33-few-labels/README.it.md)** (170 min): 1.297 immagini in archivio e il tempo di etichettarne 40. Il training normale si ferma al 75%. Con self-training, grafi, self-supervised learning e active learning, le stesse 40 etichette arrivano al 97,6%: quasi come averle tutte.
- **34. [Fine-tuning con LoRA](34-lora-finetuning/README.it.md)** (105 min): Insegnare un comportamento nuovo a un modello già addestrato, modificando meno dell'1% dei suoi numeri. Costruisci LoRA da zero, lo confronti con il fine-tuning completo e capisci quando non serve.
- **35. [Valutare un'applicazione LLM](35-llm-evals/README.it.md)** (100 min): Hai cambiato il prompt: è migliorato o peggiorato? Impari a trasformare gli errori veri in controlli automatici, a usare un LLM come giudice senza farti ingannare e a decidere se pubblicare una nuova versione.
- **36. [Sistemi di raccomandazione: scegliere che cosa mostrare](36-recommenders-ranking/README.it.md)** (145 min): Seicento film, dieci posti sullo schermo. Costruisci un sistema che impara i gusti da chi ha visto cosa, funziona anche con i film appena usciti e non si fa ingannare dai clic.

## Progetto: Tre classificatori di testo a confronto

TF-IDF con regressione logistica, embedding con classificatore lineare, transformer con fine-tuning: chi vince, e a che costo?

Circa 14 ore. **Hai finito quando:**

- [ ] Tutti i modelli usano gli stessi split e più seed
- [ ] Oltre alla qualità hai misurato latenza e costo
- [ ] La raccomandazione finale si basa sui numeri
