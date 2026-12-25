# Dados sintéticos: simular caixas e veículos diferentes

Não há como fotografar mais caixas, e cada veículo tem uma caixa diferente. A saída é **descrever** a caixa
em vez de fotografá-la: o computador desenha milhares de caixas virtuais e já sabe onde está cada fusível,
então o rótulo YOLO sai de graça.

![amostras](img/amostras_sinteticas.jpg)

*Cada moldura é um rótulo gerado automaticamente (cor = classe; azul-petróleo = slot vazio).*

## Como funciona

```
layout YAML  ──►  sorteia o que há em cada slot  ──►  desenha a caixa "de frente"  ──►  "fotografa" virtualmente
(1 por veículo)   (padrão correto + erros)            (plano canônico)                  perspectiva, tamanho, luz, ruído
                                                                                              │
                                                       rótulos = caixas dos fusíveis passadas pela mesma perspectiva
```

| Etapa | Arquivo | O que faz |
|---|---|---|
| 1. Recortes | `src/fusecheck/extract_crops.py` | Recorta a face de cada fusível nas fotos de estúdio (fundo branco/preto) → `data/crops/` |
| 2. Layout | `configs/layouts/*.yaml` | Colunas, nº de slots, tamanho e espaçamento, chance de slot vazio. **Um arquivo por tipo de veículo.** |
| 3. Gerador | `src/fusecheck/synth_box.py` | Monta a caixa, aplica perspectiva/luz/ruído, grava imagem + rótulo YOLO + `manifest.jsonl` |

```powershell
# da pasta src/fusecheck (usa os caminhos relativos ao projeto)
python extract_crops.py "<pasta 2 - Imagens [Referência]>" ..\..\data\crops
python synth_box.py --out ..\..\data\synth_v0 --n 2000 --seed 0 --split train
python synth_box.py --out ..\..\data\synth_v0 --n 300  --seed 1 --split val
```

## O que varia (e por quê)

- **Layout da caixa**: nº de colunas, slots por coluna, desalinhamento entre colunas → novos veículos sem novas fotos.
- **Configuração**: 20% padrão correto, 50% padrão com 1–4 erros (os erros mais frequentes são os pares que o
  modelo confunde: 5A↔25A e 7,5A↔10A), 30% totalmente aleatória.
- **Tamanho da imagem**: de 640×640 a 1920×1440, retrato e paisagem. A escala da caixa vai de 55% a 150% do
  tamanho que a faria caber exatamente no quadro (acima de 100% ela passa da borda; fusíveis cortados só viram
  rótulo se ≥60% estiverem visíveis).
- **Câmera**: perspectiva, rotação ±14° (8% das vezes a caixa fica de lado, a 90°), reflexo, desfoque, ruído, JPEG.
- **Cor muda pouco de propósito**: a cor é o que distingue um fusível do outro. Alterar demais o matiz
  transformaria um 10A (vermelho) em 7,5A (marrom) e ensinaria o modelo errado.

O `manifest.jsonl` guarda, por imagem, a configuração real de cada slot, o padrão correto do veículo e os
slots errados. Isso permite testar a **etapa de comparação** (esperado × achado) com gabarito, não só o detector.

## Limites (leia antes de confiar nos números)

1. **Há diferença entre sintético e real.** A caixa desenhada é plana, sem relevo, arames, relés de verdade nem
   sombras profundas. O modelo treinado só com sintético vai bem em sintético e pior numa foto real.
2. **Pouca variedade de fusível.** Hoje são 14 recortes (2 por ampère). O modelo pode "decorar" esses 14 visuais.
3. **Nunca validar só com sintético.** As 16 fotos reais da caixa ficam **fora do treino** para medir o desempenho
   de verdade (ou ficam só para o ajuste fino final, com uma parte reservada para teste).
4. **O 30A (verde) quase não aparece nas fotos reais** que olhei (3 de 16). O sintético cobre esse buraco, mas
   também não há como testá-lo no real.

## Como reduzir a diferença para o real

1. **Treinar em duas fases**: pré-treino com milhares de sintéticos → ajuste fino com as fotos reais pré-rotuladas.
2. **Trocar fusíveis dentro das fotos reais** (próximo passo): rotular as 16 fotos, depois substituir fusíveis
   por outros nos mesmos slots, mantendo luz, sombra e fundo reais. Cada foto vira dezenas de variações realistas.
3. **Usar recortes das próprias fotos da caixa** como fonte de fusíveis (~50 por foto, ~800 no total) em vez de
   só as fotos de estúdio.

## Vários veículos

O detector **não precisa saber qual é o veículo**: ele só diz "fusível de X A aqui" ou "slot vazio aqui". Cada
veículo tem seu `layout.yaml` (e sua foto padrão) para a etapa de comparação. A escolha do layout pode ser manual
(você diz qual veículo) ou automática (comparar a foto nova com a foto padrão de cada veículo por pontos de
referência). Começamos por **um veículo** e acrescentamos os outros como arquivos de configuração.
