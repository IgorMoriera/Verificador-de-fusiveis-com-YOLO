# Análise inicial dos arquivos (2026-12-18)

## O que existe

| Item | Quantidade | O que é |
|---|---|---|
| `1 - Vídeos/Fusivel_{5,7,5,10,15,20,25,30}A/` | 3 vídeos por ampère (fundo branco, preto, sem fundo), ~60 s | Um fusível de cada vez |
| `1 - Vídeos/Fisivel_misto/` | 5 vídeos de ~60 s, 1280×720 | 7 fusíveis soltos sobre mesa branca |
| `2 - Imagens [Referência]/` | 32 JPG 3024×3024 | Fotos de estúdio dos fusíveis (soltos) |
| `3 - Fotos para identificar e comparar/` | 16 fotos + 1 vídeo | **A caixa de fusíveis real** (arquivos `.DNG`, mas são JPEG de iPhone, 3024×4032) |
| `2 - Dataset [YOLO]/Dataset_para_YOLO/` | 2.100 PNG 720×720 | Frames dos vídeos de fusível único: 300 por ampère × 7 |
| `2 - Dataset [YOLO]/labels fusiveis.txt` | 9 nomes | 5A, 7,5A, 10A, 15A, 20A, 25A, 30A, Frame, Slot vazio |

## Achados

1. **Não há rótulos.** Os 2.100 PNG não têm `.txt` de caixas. O dataset ainda não é um dataset YOLO.
2. **Os 2.100 frames não servem para o objetivo final.** Mostram um único fusível preso numa garra de laboratório,
   com fundo de bancada. O alvo real é uma caixa com ~60 fusíveis lado a lado, em ângulos variados. Um detector
   treinado só neles não generaliza para a caixa. No máximo servem como complemento (aprender cor/número do fusível).
3. **As fotos da caixa são o ouro do projeto.** Caixa automotiva, 4 colunas de slots, fusíveis mini-blade.
   A 4ª coluna é quase toda vazia (`empty_slot`). Há fotos em ângulos diferentes — ótimo para generalização.
4. **O vídeo `IMG_2497.MOV` da caixa** (4,8 s, 1920×1440) tem trechos borrados; para usar, precisa filtrar por nitidez.
5. **Risco de vazamento no split.** O plano da planilha divide 70/10/20 por *frame*. Frames vizinhos do mesmo vídeo são
   quase idênticos: se uns caem no treino e outros no teste, as métricas ficam otimistas demais. Dividir por **foto/vídeo**.
6. **Cores já mapeadas** (apresentação "Validando a cor"): 5A bege-marrom, 7,5A marrom-avermelhado, 10A vermelho,
   15A azul, 20A amarelo, 25A creme, 30A verde. Pares mais confundíveis: 5A × 25A (bege) e 7,5A × 10A (vermelhos).

## Ambiente local

- Python 3.13.3, torch 2.6.0 **somente CPU**, GPU NVIDIA MX450 (2 GB — fraca demais para treinar).
- `ffmpeg` instalado. Sem `ultralytics`/`opencv` ainda.
- Conclusão: treinar no Kaggle; usar o PC só para preparar dados e rodar inferência (uma foto por vez roda bem em CPU).
