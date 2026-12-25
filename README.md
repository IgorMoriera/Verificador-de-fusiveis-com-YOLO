# Verificador de fusíveis (YOLO)

O operador escolhe o veículo, manda a foto da caixa de fusíveis pelo Telegram e recebe o laudo, posição por
posição, comparando a caixa real com o **quadro virtual** daquele veículo.

| Caixa correta | Mesma foto com 3 trocas digitais |
|:---:|:---:|
| <img src="docs/img/laudo_aprovado.jpg" width="360" alt="Laudo aprovado, 69 de 69 posições"> | <img src="docs/img/laudo_exemplo.jpg" width="360" alt="Laudo reprovado, 3 posições marcadas em vermelho"> |

*Saída do código do bot com o modelo treinado, numa foto real que o treino não usou. As imagens foram recortadas
na área dos fusíveis.*

- ✅ verde com check → fusível correto
- ❌ vermelho → fusível errado, com o que **deveria** estar ali (ex.: `deve 10A`)
- ⚠️ amarelo (`? 10A`) → posição não detectada, conferir à mão

A resposta em texto para o exemplo da direita:

```text
Veículo box_a
REPROVADO: 66/69 posições corretas
  coluna 1, posição 5: esperado 10A, achado 7,5A
  coluna 2, posição 8: esperado vazio, achado 7,5A
  coluna 4, posição 10: esperado vazio, achado 25A
```

## Como funciona

O YOLO **não aprende o que é "certo" ou "errado"**. Ele só responde *"onde há um fusível e de quantos
ampères ele é?"*. A comparação é lógica comum em cima disso:

```text
foto ──► YOLO (classe + posição) ──► colunas, de cima para baixo (real)
                                              │
quadro virtual do veículo ──────────► colunas (esperado)
                                              │
                                              ▼
                      APROVADO / REPROVADO / CONFERIR + imagem marcada
```

1. As caixas detectadas são agrupadas em colunas, mesmo com a foto um pouco inclinada.
2. Em cada coluna, as detecções são alinhadas às posições do quadro (programação dinâmica), tolerando
   fusível não detectado e até duas detecções falsas.
3. `REPROVADO` se há alguma posição errada; `CONFERIR` se falta ver alguma posição; `APROVADO` só com todas certas.
   Se a foto não bate com o veículo escolhido, o bot diz isso em vez de dar laudo.

Um único modelo serve para todos os veículos, e o "erro" não precisa existir no dataset.

## Quadro virtual do veículo

Cada veículo é um arquivo em `configs/golden/`, montado no editor [tools/editor_quadro.html](tools/editor_quadro.html)
(abra no navegador, escolha o fusível, clique nos slots e salve).

<img src="docs/img/editor_quadro.png" width="520" alt="Editor do quadro virtual com a caixa box_a">

## Resultados

Modelo `models/best.pt` (YOLO26s, imagem de 1280 px), medido em PC sem GPU: cerca de 0,5 s por foto.

| Teste | Fotos | Resultado |
|---|---:|---|
| Fotos reais separadas para teste | 3 | 3 APROVADO, 69/69 posições |
| Todas as fotos reais (inclui as de treino) | 16 | nenhuma leitura errada; 12 APROVADO e 4 CONFERIR (posições não detectadas) |
| Trocas digitais sobre as 3 fotos de teste | 90 | 90 REPROVADO; 1.847 de 1.847 posições erradas apontadas, nenhum alarme falso |
| As mesmas, reduzidas como o Telegram envia | 90 | 1.846 de 1.847 posições erradas apontadas, nenhum alarme falso |
| Girada ±5° e escurecida | 9 | APROVADO |
| Clareada demais | 3 | 9 alarmes falsos (7,5A lido como 10A, 5A como 25A) |
| Desfocada | 3 | CONFERIR |
| Só parte da caixa | 6 | CONFERIR, nunca APROVADO |

> **O que esses números não provam:** todas as fotos reais são da **mesma caixa**, com **uma** configuração,
> feitas com o mesmo celular. As trocas são recortes colados. O desempenho em outra caixa, outra luz ou outro
> celular ainda não foi medido.

## Treino

Feito no Kaggle (GPU T4), em duas etapas: transferência de aprendizado com dados sintéticos e reais, depois ajuste
fino só com fotos reais. O passo a passo, com os parâmetros e o porquê de cada um, está em
**[docs/03-treino-e-ajuste-fino.md](docs/03-treino-e-ajuste-fino.md)**.

### Dados

| Fonte | O que ensina | Como é feita |
|---|---|---|
| 3.000 imagens sintéticas | fusível em qualquer posição e formatos de caixa variados | `synth_box.py` ([docs/01](docs/01-dados-sinteticos.md)) |
| 16 fotos reais | luz, plástico e câmera de verdade | `propagate_labels.py` ([docs/02](docs/02-pre-rotulacao.md)) |
| Trocas digitais (30 por foto) | configurações novas sobre as fotos reais | `swap_augment.py` |

A divisão é **por foto**: 11 de treino, 2 de validação e 3 de teste.

**Sintéticas** (a cor da moldura é a classe, gerada junto com a imagem):

![Amostras sintéticas](docs/img/amostras_sinteticas.jpg)

**As 16 fotos reais pré-rotuladas:**

![As 16 fotos reais com as caixas](docs/img/prerotulacao_16_fotos.jpg)

**Troca digital** (antes e depois):

<img src="docs/img/troca_digital.jpg" width="420" alt="Trecho da caixa antes e depois da troca digital">

### Classes (8)

`fuse_5A, fuse_7_5A, fuse_10A, fuse_15A, fuse_20A, fuse_25A, fuse_30A, empty_slot`
([configs/classes.txt](configs/classes.txt)). Não há fusível de 30A nas fotos reais: ele só foi aprendido no
sintético e **nunca foi testado numa foto real**.

## Como usar

```powershell
pip install -r requirements.txt
```

O modelo treinado já vem em `models/best.pt`.

### Bot do Telegram

No Telegram, fale com o **@BotFather**, envie `/newbot` e copie o token. O token é uma senha: não o coloque em
nenhum arquivo.

```powershell
$env:TELEGRAM_TOKEN = "<token>"
$env:TELEGRAM_CHAT_IDS = "<seu chat id>"
python src/fusecheck/bot_telegram.py models/best.pt
```

Não sabe o chat id? Rode sem ele e envie `/start`: o bot responde com o número. Depois, na conversa,
`/veiculo box_a` e a foto (caixa inteira, colunas na vertical).

O computador precisa ficar ligado com o bot rodando. As fotos passam pelos servidores do Telegram.

### Treinar de novo

Precisa dos dados em `data/`, que não estão no repositório (são gerados a partir das fotos originais).

```powershell
python src/fusecheck/pack_kaggle.py
```

1. Em kaggle.com, crie um dataset **privado** com `outputs/fusecheck_kaggle.zip` (tem fotos da caixa real).
2. Crie um notebook e importe [notebooks/treino_kaggle.ipynb](notebooks/treino_kaggle.ipynb).
3. Adicione o dataset em *Add Input*, escolha **GPU T4 x2** e ligue **Internet**.
4. Mude `TESTE_RAPIDO` para `False` e rode com **Save Version → Save & Run All**.
5. Baixe o `best.pt` para `models/best.pt`, ou use
   `python src/fusecheck/baixar_modelo.py <usuario>/<notebook>`.

### Testes

```powershell
python src/fusecheck/test_laudo.py
```

```powershell
python src/fusecheck/test_bot.py
```

```powershell
python src/fusecheck/test_baixar.py
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/fusecheck/` | Código: preparação dos dados, laudo e bot |
| `tools/` | Editor do quadro virtual |
| `notebooks/` | Notebook de treino para o Kaggle |
| `models/` | Modelo treinado (`best.pt`) |
| `configs/` | Classes, formatos de caixa do sintético (`layouts/`) e quadros dos veículos (`golden/`) |
| `docs/` | Documentação e imagens |

Vídeos, fotos originais e dados gerados não estão no repositório.

## Próximos passos

- [ ] Testar o bot no Telegram de verdade, com fotos novas (outro celular, outra luz)
- [ ] Conferir o quadro `configs/golden/box_a_classes.yaml` (as 16 fotos reais herdaram essa leitura)
- [ ] Juntar fotos de outras caixas, com 30A, e treinar de novo
- [ ] Reduzir a confusão entre 7,5A e 10A em fotos claras

## Licença de terceiros

O projeto usa o [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), distribuído sob **AGPL-3.0**.
Uso comercial em código fechado exige a licença paga da Ultralytics.
