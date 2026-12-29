[ML Engineer from scratch](../../README.it.md)

# Modulo 5: Le basi del deep learning

*Livello: Fondamenta.* Reti neurali, attention e un metodo per capire che cosa non va quando un modello non impara.

[English](README.md) · Italiano

## Lezioni

- **26. [La tua prima rete neurale completa](26-neural-network/README.it.md)** (180 min): Metti insieme tutto il modulo: matrici, softmax, cross-entropy, backpropagation e mini-batch. Con il solo NumPy costruisci una rete che separa tre spirali intrecciate.
- **27. [Il training loop in PyTorch](27-pytorch-training-loop/README.it.md)** (140 min): Cinque righe che si ripetono migliaia di volte: è così che impara quasi ogni rete neurale. Le scrivi una per una, aggiungi validation e checkpoint, e impari a riprendere un training interrotto.
- **28. [La rete non impara: come trovare il problema](28-training-debugging/README.it.md)** (135 min): Le reti neurali si rompono in silenzio: nessun errore, solo un modello mediocre. Impari sei controlli da fare sempre nello stesso ordine, e li metti alla prova su cinque reti difettose.
- **29. [Reti convoluzionali e ricorrenti: immagini, segnali, sequenze](29-cnn-rnn/README.it.md)** (170 min): Una rete densa non sa che due pixel sono vicini, né che ieri viene prima di oggi. Costruisci le due famiglie che lo sanno, vedi dove funzionano, dove dimenticano, e quando sceglierle ancora oggi al posto di un transformer.
- **30. [Embedding: rappresentare il significato con i vettori](30-embeddings/README.it.md)** (150 min): Come fa un computer a sapere che gatto e cane si assomigliano più di gatto e camion? Lo scopre dai testi, e tu costruisci il sistema che lo fa: prima contando le parole, poi con una piccola rete.
- **31. [Attention: come le parole si influenzano a vicenda](31-attention/README.it.md)** (170 min): Il meccanismo al centro di tutti gli LLM, costruito un passo alla volta: query, key, value, maschera causale, multi-head, posizione e KV cache.

## Progetto: La rete che non impara

Addestra una rete in PyTorch su immagini piccole, poi rompila apposta in cinque modi diversi e costruisci una guida per riconoscere ogni guasto dalle curve.

Circa 12 ore. **Hai finito quando:**

- [ ] La rete batte una regressione logistica sugli stessi dati, con più seed
- [ ] Per ogni guasto hai la curva, la causa e la correzione
- [ ] Un'altra persona, con la tua guida, trova un guasto che non le hai detto
