[ML Engineer from scratch](../../README.it.md)

# Modulo 4: Le basi del deep learning

Reti neurali, attention e un metodo per capire che cosa non va quando un modello non impara.

[English](README.md) · Italiano

## Lezioni

- **14. [Una rete neurale completa in NumPy](14-neural-network/README.it.md)** (100 min): Forward, backpropagation e training su dati non lineari, senza usare framework.
- **15. [Il training loop in PyTorch, riga per riga](15-pytorch-training-loop/README.it.md)** (80 min): Dataset, loop, validation e checkpoint: la struttura che riuserai in ogni progetto.
- **16. [Cosa fare quando la rete non impara](16-training-debugging/README.it.md)** (60 min): Un metodo di debug: dal singolo batch alle curve, un controllo alla volta.
- **17. [Embedding: rappresentare il significato con i vettori](17-embeddings/README.it.md)** (80 min): Come si ricavano dal contesto, come si confrontano e come si usano per la ricerca semantica.
- **18. [L'attention, un tensore alla volta](18-attention/README.it.md)** (100 min): Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer.

## Progetto: Tre classificatori di testo a confronto

TF-IDF con regressione logistica, embedding con classificatore lineare, transformer con fine-tuning: chi vince, e a che costo?

Circa 14 ore. **Hai finito quando:**

- [ ] Tutti i modelli usano gli stessi split e più seed
- [ ] Oltre alla qualità hai misurato latenza e costo
- [ ] La raccomandazione finale si basa sui numeri
