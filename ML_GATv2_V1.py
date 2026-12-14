# ML_GATv2 
# GATv2 - Graph Attention Network v2 



# ======================================================================
# ML_GATv2_V1.py
# ======================================================================
#
# Graph Machine Learning
#
# Graph Attention Network V2
# Dynamic Historical Graph
# Multi-Head Dynamic Attention
# Edge-Conditioned Message Passing
# Complete Seven-Node Subgraph Distribution
# Exact Combinatorial Normalization
# Exact Global MAP
#
# Loto 7/39
#
# Python 3.11.13
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# Svaki broj od 1 do 39 predstavlja jedan cvor grafa.
#
# Poslednje poznato kolo formira sedam aktivnih izvora.
#
# Svih 39 brojeva prima informacije iz aktivnih izvora.
#
# Istorijski graf sadrzi:
#
# - usmerene prelaze izmedju brojeva
# - zajednicka pojavljivanja
# - promene aktivnosti
# - vremensku dinamiku cvorova
# - zavisnosti izmedju prethodnih i narednih kola
#
# GATv2 koristi dinamicku paznju.
#
# Znacaj svakog izvora zavisi od konkretnog cvora
# koji prima informaciju.
#
# Naucene reprezentacije cvorova odredjuju potencijale
# svih 741 neuredjenih parova.
#
# Svaka sedmorka formira kompletan podgraf sa 21 granom.
#
# Zajednicka raspodela koristi kvadrat zbira naucenih
# pozitivnih skora svih 21 grana.
#
# Normalizacija se racuna egzaktnom kombinatorikom.
#
# NEXT se dobija potpunom pretragom svih sedmorki.
#
# ======================================================================

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

try:

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

except ImportError as error:

    raise ImportError(
        "Nedostaje PyTorch. "
        "Instalacija: python3 -m pip install torch"
    ) from error


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)

torch.manual_seed(39)

torch.set_num_threads(4)

torch.use_deterministic_algorithms(True)


# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

N_EDGES = math.comb(N, 2)

DRAW_EDGES = math.comb(K, 2)

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

MAX_CONSECUTIVE = 4

DEVICE = torch.device("cpu")

MODEL_DTYPE = torch.float32

BATCH_SIZE = 128

MAP_BLOCK_SIZE = 32768

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# ARHITEKTURA I PARAMETRI
# ======================================================================

ARCHITECTURES = (
    (2, 6),
    (4, 6),
)

EPOCH_CHECKPOINTS = (
    4,
    10,
    20,
)

PREDICTION_SCALES = (
    0.15,
    0.40,
    0.80,
    1.50,
)

EMBEDDING_SIZE = 12

LEARNING_RATE = 0.008

WEIGHT_DECAY = 0.0005

GRADIENT_CLIP = 1.0

EDGE_FEATURES = 6


# ======================================================================
# INDEKSI NEUREDJENIH PAROVA
# ======================================================================

EDGE_I, EDGE_J = np.triu_indices(
    N,
    k=1
)

DRAW_I, DRAW_J = np.triu_indices(
    K,
    k=1
)

EDGE_INDEX = np.full(
    (N, N),
    -1,
    dtype=np.int32
)

EDGE_INDEX[
    EDGE_I,
    EDGE_J
] = np.arange(
    N_EDGES,
    dtype=np.int32
)

EDGE_INDEX[
    EDGE_J,
    EDGE_I
] = np.arange(
    N_EDGES,
    dtype=np.int32
)


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    heads: int
    head_size: int
    epochs: int
    scale: float


@dataclass
class Dataset:

    draws: np.ndarray

    node_features: torch.Tensor
    edge_features: torch.Tensor

    sources: torch.Tensor
    targets: torch.Tensor

    node_size: int


@dataclass
class Distribution:

    edge_weights: np.ndarray
    partition: float


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray

    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    edge_weights: np.ndarray
    attention: np.ndarray

    partition: float


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je sedam brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64
    )

    if len(draws) < 300:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# BINARNA REPREZENTACIJA KOLA
# ======================================================================

def membership_matrix(draws):

    membership = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    membership[
        np.arange(len(draws))[:, None],
        draws
    ] = 1.0

    if not np.all(
        membership.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravna reprezentacija istorijskih kola."
        )

    return membership


# ======================================================================
# BEZBEDNO DELJENJE
# ======================================================================

def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=np.float64
    )

    denominator = np.asarray(
        denominator,
        dtype=np.float64
    )

    shape = np.broadcast_shapes(
        numerator.shape,
        denominator.shape
    )

    return np.divide(
        numerator,
        denominator,
        out=np.zeros(
            shape,
            dtype=np.float64
        ),
        where=np.abs(denominator) > EPS
    )


# ======================================================================
# DINAMICKI ISTORIJSKI GRAF
#
# Directed transitions:
#
# T(i,j) = broj prelaza kod kojih je i bio prisutan
# u prethodnom kolu, a j u narednom kolu.
#
# Cooccurrence:
#
# C(i,j) = broj poznatih kola koja sadrze i i j.
#
# Recent transitions:
#
# Eksponencijalno priguseni istorijski prelazi.
#
# Svako trenutno stanje koristi samo poznatu istoriju.
# ======================================================================

class HistoricalGraph:

    def __init__(self):

        self.count = 0

        self.occurrences = np.zeros(
            N,
            dtype=np.float64
        )

        self.last_seen = np.full(
            N,
            -1,
            dtype=np.int64
        )

        self.interval_sum = np.zeros(
            N,
            dtype=np.float64
        )

        self.interval_squared = np.zeros(
            N,
            dtype=np.float64
        )

        self.interval_count = np.zeros(
            N,
            dtype=np.float64
        )

        self.transitions = np.zeros(
            (N, N),
            dtype=np.float64
        )

        self.source_count = np.zeros(
            N,
            dtype=np.float64
        )

        self.cooccurrence = np.zeros(
            (N, N),
            dtype=np.float64
        )

        self.recent_transitions = np.zeros(
            (N, N),
            dtype=np.float64
        )

        self.recent_sources = np.zeros(
            N,
            dtype=np.float64
        )

        self.fast_activity = np.zeros(
            N,
            dtype=np.float64
        )

        self.slow_activity = np.zeros(
            N,
            dtype=np.float64
        )

        self.fast_mass = 0.0
        self.slow_mass = 0.0

        self.fast_decay = math.exp(
            -1.0 / 12.0
        )

        self.slow_decay = math.exp(
            -1.0 / 96.0
        )

        self.transition_decay = math.exp(
            -1.0 / 128.0
        )

        self.previous = None
        self.before_previous = None

    def observe(self, current):

        index = self.count

        active = np.flatnonzero(
            current > 0.0
        )

        # ----------------------------------------------------------
        # Vremenski intervali cvorova.
        # ----------------------------------------------------------

        known = active[
            self.last_seen[active] >= 0
        ]

        intervals = (
            index - self.last_seen[known]
        ).astype(np.float64)

        self.interval_sum[known] += intervals

        self.interval_squared[known] += (
            intervals ** 2
        )

        self.interval_count[known] += 1.0

        self.last_seen[active] = index

        self.occurrences += current

        # ----------------------------------------------------------
        # Neusmerene istorijske veze.
        # ----------------------------------------------------------

        self.cooccurrence[
            np.ix_(
                active,
                active
            )
        ] += 1.0

        # ----------------------------------------------------------
        # Usmerene istorijske veze.
        # ----------------------------------------------------------

        if self.previous is not None:

            previous_active = np.flatnonzero(
                self.previous > 0.0
            )

            self.transitions[
                np.ix_(
                    previous_active,
                    active
                )
            ] += 1.0

            self.source_count += (
                self.previous
            )

            self.recent_transitions *= (
                self.transition_decay
            )

            self.recent_sources *= (
                self.transition_decay
            )

            self.recent_transitions[
                np.ix_(
                    previous_active,
                    active
                )
            ] += 1.0

            self.recent_sources += (
                self.previous
            )

        # ----------------------------------------------------------
        # Vremenska dinamika aktivnosti.
        # ----------------------------------------------------------

        self.fast_activity *= self.fast_decay
        self.fast_activity += current

        self.slow_activity *= self.slow_decay
        self.slow_activity += current

        self.fast_mass = (
            self.fast_decay * self.fast_mass
            + 1.0
        )

        self.slow_mass = (
            self.slow_decay * self.slow_mass
            + 1.0
        )

        self.before_previous = self.previous

        self.previous = current.copy()

        self.count += 1

    def verify(self):

        expected_transitions = (
            (self.count - 1)
            * K
            * K
        )

        if self.transitions.sum() != expected_transitions:

            raise RuntimeError(
                "Nepotpuna masa usmerenih prelaza."
            )

        expected_cooccurrence = (
            self.count
            * K
            * K
        )

        if self.cooccurrence.sum() != expected_cooccurrence:

            raise RuntimeError(
                "Nepotpuna masa zajednickih pojavljivanja."
            )

        if not np.array_equal(
            self.cooccurrence,
            self.cooccurrence.T
        ):

            raise RuntimeError(
                "Graf zajednickih pojavljivanja nije simetrican."
            )

    def node_features(
        self,
        membership,
        prefix
    ):

        t = self.count

        current = self.previous

        source_nodes = np.flatnonzero(
            current > 0.0
        )

        features = []

        # ----------------------------------------------------------
        # Trenutna i prethodna aktivnost.
        # ----------------------------------------------------------

        features.append(
            current
        )

        if self.before_previous is None:

            features.append(
                np.zeros(N)
            )

            features.append(
                np.zeros(N)
            )

        else:

            features.append(
                self.before_previous
            )

            features.append(
                current - self.before_previous
            )

        # ----------------------------------------------------------
        # Aktivnosti prethodnih kola.
        # ----------------------------------------------------------

        for lag in (
            3,
            4,
            5,
            7,
            10
        ):

            if t >= lag:

                features.append(
                    membership[t - lag]
                )

            else:

                features.append(
                    np.zeros(N)
                )

        global_rate = (
            self.occurrences / t
        )

        features.append(
            global_rate
        )

        # ----------------------------------------------------------
        # Vremenski prozori.
        # ----------------------------------------------------------

        window_rates = {}

        for window in (
            8,
            16,
            32,
            64,
            128
        ):

            start = max(
                0,
                t - window
            )

            rate = (
                prefix[t]
                - prefix[start]
            ) / (t - start)

            window_rates[window] = rate

            features.append(
                rate
            )

            features.append(
                rate - global_rate
            )

        features.append(
            window_rates[8]
            - window_rates[32]
        )

        features.append(
            window_rates[16]
            - window_rates[64]
        )

        features.append(
            window_rates[32]
            - window_rates[128]
        )

        # ----------------------------------------------------------
        # Eksponencijalna promena aktivnosti.
        # ----------------------------------------------------------

        fast_rate = (
            self.fast_activity
            / self.fast_mass
        )

        slow_rate = (
            self.slow_activity
            / self.slow_mass
        )

        features.append(
            fast_rate
        )

        features.append(
            slow_rate
        )

        features.append(
            fast_rate - slow_rate
        )

        # ----------------------------------------------------------
        # Vremenski intervali.
        # ----------------------------------------------------------

        age = np.where(
            self.last_seen >= 0,
            t - 1 - self.last_seen,
            t
        ).astype(np.float64)

        mean_interval = safe_divide(
            self.interval_sum,
            self.interval_count
        )

        second_moment = safe_divide(
            self.interval_squared,
            self.interval_count
        )

        deviation = np.sqrt(
            np.maximum(
                second_moment
                - mean_interval ** 2,
                0.0
            )
        )

        features.append(
            np.log1p(age) / 4.0
        )

        features.append(
            np.log1p(mean_interval) / 4.0
        )

        features.append(
            np.log1p(deviation) / 4.0
        )

        features.append(
            np.tanh(
                safe_divide(
                    age,
                    mean_interval
                )
            )
        )

        features.append(
            np.tanh(
                safe_divide(
                    age - mean_interval,
                    deviation
                )
            )
        )

        # ----------------------------------------------------------
        # Strukturne osobine istorijskog grafa.
        # ----------------------------------------------------------

        transition_rates = safe_divide(
            self.transitions,
            self.source_count[:, None]
        )

        incoming = transition_rates[
            source_nodes
        ]

        features.append(
            incoming.mean(axis=0)
        )

        features.append(
            incoming.std(axis=0)
        )

        features.append(
            incoming.max(axis=0)
        )

        features.append(
            incoming.mean(axis=0)
            - global_rate
        )

        features.append(
            np.diag(
                transition_rates
            )
        )

        features.append(
            transition_rates.std(axis=1)
        )

        features.append(
            transition_rates.std(axis=0)
        )

        matrix = np.column_stack(
            features
        )

        if not np.all(
            np.isfinite(matrix)
        ):

            raise RuntimeError(
                "Neispravne karakteristike cvorova."
            )

        return matrix.astype(
            np.float32
        )

    def edge_features(self):

        current = self.previous

        source_nodes = np.flatnonzero(
            current > 0.0
        )

        global_rate = (
            self.occurrences / self.count
        )

        # ----------------------------------------------------------
        # Usmereni prelaz:
        #
        # izvor iz prethodnog kola -> kandidat.
        #
        # Rezultat ima oblik 39 x 7.
        # ----------------------------------------------------------

        forward = safe_divide(
            self.transitions[
                source_nodes,
                :
            ],
            self.source_count[
                source_nodes,
                None
            ]
        ).T

        # ----------------------------------------------------------
        # Obrnuti istorijski smer.
        # ----------------------------------------------------------

        reverse = safe_divide(
            self.transitions[
                :,
                source_nodes
            ],
            self.source_count[:, None]
        )

        # ----------------------------------------------------------
        # Istorijska zajednicka pojavljivanja.
        # ----------------------------------------------------------

        joint = safe_divide(
            self.cooccurrence[
                :,
                source_nodes
            ],
            self.occurrences[
                source_nodes
            ][None, :]
        )

        diagonal = (
            np.arange(N)[:, None]
            == source_nodes[None, :]
        )

        joint = np.where(
            diagonal,
            0.0,
            joint
        )

        # ----------------------------------------------------------
        # Priguseni istorijski prelazi.
        # ----------------------------------------------------------

        recent = safe_divide(
            self.recent_transitions[
                source_nodes,
                :
            ],
            self.recent_sources[
                source_nodes,
                None
            ]
        ).T

        # ----------------------------------------------------------
        # Odstupanje od istorijske aktivnosti kandidata.
        # ----------------------------------------------------------

        lift = (
            forward
            - global_rate[:, None]
        )

        # ----------------------------------------------------------
        # Dinamicka promena usmerenog odnosa.
        # ----------------------------------------------------------

        change = (
            recent - forward
        )

        matrix = np.stack(
            (
                forward,
                reverse,
                joint,
                recent,
                lift,
                change
            ),
            axis=-1
        )

        if matrix.shape != (
            N,
            K,
            EDGE_FEATURES
        ):

            raise RuntimeError(
                "Pogresna dimenzija istorijskih veza."
            )

        if not np.all(
            np.isfinite(matrix)
        ):

            raise RuntimeError(
                "Neispravne karakteristike grana."
            )

        return matrix.astype(
            np.float32
        )


# ======================================================================
# HRONOLOSKA KONSTRUKCIJA GRAFOVA
#
# Graf indeksa t sadrzi samo poznata kola 0,...,t.
#
# Cilj grafa indeksa t je kolo t+1.
#
# Poslednji graf koristi kompletnu dostupnu istoriju
# i namenjen je za NEXT.
# ======================================================================

def prepare_dataset(draws):

    membership = membership_matrix(
        draws
    )

    prefix = np.vstack(
        (
            np.zeros(
                (1, N),
                dtype=np.float64
            ),
            np.cumsum(
                membership,
                axis=0
            )
        )
    )

    n = len(draws)

    graph = HistoricalGraph()

    node_features = None

    edge_features = np.empty(
        (
            n,
            N,
            K,
            EDGE_FEATURES
        ),
        dtype=np.float32
    )

    for index in range(n):

        graph.observe(
            membership[index]
        )

        nodes = graph.node_features(
            membership,
            prefix
        )

        edges = graph.edge_features()

        if node_features is None:

            node_features = np.empty(
                (
                    n,
                    N,
                    nodes.shape[1]
                ),
                dtype=np.float32
            )

        node_features[index] = nodes
        edge_features[index] = edges

    graph.verify()

    if graph.count != n:

        raise RuntimeError(
            "Nepotpuna istorija grafova."
        )

    target_edges = EDGE_INDEX[
        draws[1:, DRAW_I],
        draws[1:, DRAW_J]
    ]

    if target_edges.shape != (
        n - 1,
        DRAW_EDGES
    ):

        raise RuntimeError(
            "Pogresan broj ciljnih grana."
        )

    if np.any(
        target_edges < 0
    ):

        raise RuntimeError(
            "Neispravni indeksi ciljnih grana."
        )

    return Dataset(
        draws=draws,
        node_features=torch.from_numpy(
            node_features
        ),
        edge_features=torch.from_numpy(
            edge_features
        ),
        sources=torch.as_tensor(
            draws,
            dtype=torch.long
        ),
        targets=torch.as_tensor(
            target_edges,
            dtype=torch.long
        ),
        node_size=node_features.shape[-1]
    )


# ======================================================================
# DETERMINISTICKA INICIJALIZACIJA
#
# Bez slucajnog generisanja tezina.
#
# Analiticke pocetne vrednosti menjaju se tokom ucenja.
# ======================================================================

def deterministic_matrix(
    rows,
    columns,
    phase,
    gain
):

    i = torch.arange(
        1,
        rows + 1,
        dtype=torch.float64
    )[:, None]

    j = torch.arange(
        1,
        columns + 1,
        dtype=torch.float64
    )[None, :]

    values = (
        torch.sin(
            (i + phase)
            * (j + 0.31)
            * 1.618033988749895
        )
        +
        torch.cos(
            (i + 0.79)
            * (j + phase)
            * 0.754877666246693
        )
    )

    norm = torch.linalg.vector_norm(
        values,
        dim=1,
        keepdim=True
    )

    values = (
        gain
        * values
        / torch.clamp(
            norm,
            min=1.0e-12
        )
    )

    return values.to(
        dtype=MODEL_DTYPE
    )


class DeterministicLinear(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        phase,
        gain=1.0,
        bias=True
    ):

        super().__init__()

        self.weight = nn.Parameter(
            deterministic_matrix(
                output_size,
                input_size,
                phase,
                gain
            )
        )

        if bias:

            self.bias = nn.Parameter(
                torch.zeros(
                    output_size,
                    dtype=MODEL_DTYPE
                )
            )

        else:

            self.register_parameter(
                "bias",
                None
            )

    def forward(self, values):

        return F.linear(
            values,
            self.weight,
            self.bias
        )


# ======================================================================
# GATv2 DINAMICKA PAZNJA
#
# Za kandidata i i aktivni istorijski izvor j:
#
# e_ij =
#
# a^T LeakyReLU(
#     Theta_target * x_i
#   + Theta_source * x_j
#   + Theta_edge * edge_ij
# )
#
# alpha_ij = softmax_j(e_ij)
#
# Svaka glava paznje ima sopstvene naucene parametre.
#
# Nelinearnost se primenjuje pre zavrsne projekcije
# paznje, sto omogucava dinamicko rangiranje izvora
# za razlicite prijemne cvorove.
# ======================================================================

class DynamicGATv2(nn.Module):

    def __init__(
        self,
        node_size,
        heads,
        head_size
    ):

        super().__init__()

        self.heads = heads
        self.head_size = head_size

        width = heads * head_size

        self.target_projection = DeterministicLinear(
            node_size,
            width,
            phase=0.31,
            gain=1.0
        )

        self.source_projection = DeterministicLinear(
            node_size,
            width,
            phase=1.73,
            gain=1.0
        )

        self.edge_projection = DeterministicLinear(
            EDGE_FEATURES,
            width,
            phase=2.87,
            gain=1.0,
            bias=False
        )

        self.message_projection = DeterministicLinear(
            node_size,
            width,
            phase=3.41,
            gain=1.0
        )

        self.edge_message = DeterministicLinear(
            EDGE_FEATURES,
            width,
            phase=4.93,
            gain=0.70,
            bias=False
        )

        self.attention_vector = nn.Parameter(
            deterministic_matrix(
                heads,
                head_size,
                phase=5.37,
                gain=1.0
            )
        )

        self.residual = DeterministicLinear(
            node_size,
            width,
            phase=6.83,
            gain=0.65
        )

        self.normalization = nn.LayerNorm(
            width
        )

    def forward(
        self,
        nodes,
        edges,
        source_indices
    ):

        batch = nodes.shape[0]

        batch_indices = torch.arange(
            batch,
            device=nodes.device
        )[:, None]

        # ----------------------------------------------------------
        # Aktivni izvori poslednjeg poznatog kola.
        # ----------------------------------------------------------

        sources = nodes[
            batch_indices,
            source_indices
        ]

        # ----------------------------------------------------------
        # Posebne projekcije izvora i kandidata.
        # ----------------------------------------------------------

        target = self.target_projection(
            nodes
        ).reshape(
            batch,
            N,
            self.heads,
            self.head_size
        )

        source = self.source_projection(
            sources
        ).reshape(
            batch,
            K,
            self.heads,
            self.head_size
        )

        edge_values = self.edge_projection(
            edges
        ).reshape(
            batch,
            N,
            K,
            self.heads,
            self.head_size
        )

        # ----------------------------------------------------------
        # Dinamicka GATv2 nelinearnost.
        # ----------------------------------------------------------

        combined = (
            target[:, :, None, :, :]
            + source[:, None, :, :, :]
            + edge_values
        )

        activated = F.leaky_relu(
            combined,
            negative_slope=0.2
        )

        attention_logits = (
            activated
            * self.attention_vector[
                None,
                None,
                None,
                :,
                :
            ]
        ).sum(
            dim=-1
        )

        # Normalizacija preko sedam aktivnih izvora.

        attention = torch.softmax(
            attention_logits,
            dim=2
        )

        # ----------------------------------------------------------
        # Prenos poruka duz istorijskih veza.
        # ----------------------------------------------------------

        source_messages = self.message_projection(
            sources
        ).reshape(
            batch,
            K,
            self.heads,
            self.head_size
        )

        edge_messages = self.edge_message(
            edges
        ).reshape(
            batch,
            N,
            K,
            self.heads,
            self.head_size
        )

        messages = (
            source_messages[
                :,
                None,
                :,
                :,
                :
            ]
            + edge_messages
        )

        aggregated = (
            attention.unsqueeze(-1)
            * messages
        ).sum(
            dim=2
        )

        aggregated = aggregated.reshape(
            batch,
            N,
            self.heads * self.head_size
        )

        residual = self.residual(
            nodes
        )

        hidden = self.normalization(
            aggregated
            + residual
        )

        hidden = F.elu(
            hidden
        )

        return hidden, attention


# ======================================================================
# GATv2 REGRESIJA POTENCIJALA GRANA
#
# Iz reprezentacija cvorova formiram simetricne
# medjusobne interakcije.
#
# Za svaki par i,j koristimo:
#
# - naucene doprinose pojedinacnih cvorova
# - proizvod njihovih reprezentacija
# - apsolutnu razliku reprezentacija
#
# Dobijam 741 dinamicni regresioni skor.
# ======================================================================

class GATv2DistributionModel(nn.Module):

    def __init__(
        self,
        node_size,
        heads,
        head_size
    ):

        super().__init__()

        self.graph_attention = DynamicGATv2(
            node_size,
            heads,
            head_size
        )

        width = (
            heads * head_size
        )

        self.embedding = DeterministicLinear(
            width,
            EMBEDDING_SIZE,
            phase=7.29,
            gain=0.75
        )

        self.node_potential = DeterministicLinear(
            width,
            1,
            phase=8.73,
            gain=0.20
        )

        self.product_coefficients = nn.Parameter(
            deterministic_matrix(
                1,
                EMBEDDING_SIZE,
                phase=9.41,
                gain=0.35
            ).reshape(-1)
        )

        self.distance_coefficients = nn.Parameter(
            deterministic_matrix(
                1,
                EMBEDDING_SIZE,
                phase=10.67,
                gain=0.25
            ).reshape(-1)
        )

        self.register_buffer(
            "edge_i",
            torch.as_tensor(
                EDGE_I,
                dtype=torch.long
            )
        )

        self.register_buffer(
            "edge_j",
            torch.as_tensor(
                EDGE_J,
                dtype=torch.long
            )
        )

    def forward(
        self,
        nodes,
        edges,
        sources,
        return_attention=False
    ):

        hidden, attention = self.graph_attention(
            nodes,
            edges,
            sources
        )

        embedding = torch.tanh(
            self.embedding(
                hidden
            )
        )

        node_potential = self.node_potential(
            hidden
        ).squeeze(-1)

        first = embedding[
            :,
            self.edge_i,
            :
        ]

        second = embedding[
            :,
            self.edge_j,
            :
        ]

        product_interaction = (
            first
            * second
            * self.product_coefficients
        ).sum(
            dim=-1
        )

        distance_interaction = (
            torch.abs(
                first - second
            )
            * self.distance_coefficients
        ).sum(
            dim=-1
        )

        individual_interaction = (
            node_potential[
                :,
                self.edge_i
            ]
            + node_potential[
                :,
                self.edge_j
            ]
        )

        raw_scores = (
            individual_interaction
            + product_interaction
            + distance_interaction
        )

        # Ogranicena regresiona skala obezbedjuje
        # numericku stabilnost tokom ucenja.

        scores = torch.tanh(
            raw_scores
        )

        if return_attention:

            return scores, attention

        return scores


# ======================================================================
# KOMBINATORNA NORMALIZACIJA
#
# Za pozitivne tezine grana w_e:
#
# A(S) = suma_{e unutar S} w_e
#
# Score(S) = A(S)**2
#
# P(S) = Score(S) / Z
#
# Svaka sedmorka sadrzi tacno 21 granu.
#
# Kvadrat zbira razvija se na:
#
# 1. Kvadrate pojedinacnih grana.
# 2. Proizvode razlicitih grana sa zajednickim cvorom.
# 3. Proizvode disjunktnih grana.
#
# Jedna grana zauzima dva cvora.
#
# Dve razlicite susedne grane zauzimaju tri cvora.
#
# Dve disjunktne grane zauzimaju cetiri cvora.
#
# Zato su multipliciteti:
#
# C(n-2, 5)
# C(n-3, 4)
# C(n-4, 3)
#
# Time dobijam egzaktnu partition funkciju
# bez enumeracije svih sedmorki tokom treninga.
# ======================================================================

@lru_cache(maxsize=8)
def incidence_matrix(n):

    first, second = np.triu_indices(
        n,
        k=1
    )

    count = len(first)

    matrix = np.zeros(
        (count, n),
        dtype=np.float64
    )

    matrix[
        np.arange(count),
        first
    ] = 1.0

    matrix[
        np.arange(count),
        second
    ] = 1.0

    return torch.from_numpy(
        matrix
    )


def exact_partition(
    weights,
    n=N
):

    if weights.ndim != 2:

        raise ValueError(
            "Pogresna dimenzija tezina grana."
        )

    expected_edges = math.comb(
        n,
        2
    )

    if weights.shape[1] != expected_edges:

        raise ValueError(
            "Pogresan broj grana."
        )

    # Normalizaciju racunam u dvostrukoj preciznosti.

    values = weights.to(
        torch.float64
    )

    incidence = incidence_matrix(
        n
    ).to(
        device=values.device
    )

    # --------------------------------------------------------------
    # Suma kvadrata pojedinacnih grana.
    # --------------------------------------------------------------

    squared_sum = (
        values ** 2
    ).sum(
        dim=1
    )

    # --------------------------------------------------------------
    # Suma tezina svih grana koje dodiruju svaki cvor.
    # --------------------------------------------------------------

    vertex_sums = (
        values @ incidence
    )

    # --------------------------------------------------------------
    # Uredjeni parovi razlicitih grana sa zajednickim cvorom.
    #
    # Svaka pojedinacna grana ulazi u zbir kvadrata
    # oba svoja krajnja cvora.
    # --------------------------------------------------------------

    touching = (
        (
            vertex_sums ** 2
        ).sum(dim=1)
        - 2.0 * squared_sum
    )

    # --------------------------------------------------------------
    # Svi uredjeni parovi grana.
    # --------------------------------------------------------------

    all_pairs = (
        values.sum(dim=1) ** 2
    )

    # --------------------------------------------------------------
    # Uredjeni parovi disjunktnih grana.
    # --------------------------------------------------------------

    disjoint = (
        all_pairs
        - squared_sum
        - touching
    )

    count_single = math.comb(
        n - 2,
        K - 2
    )

    count_touching = math.comb(
        n - 3,
        K - 3
    )

    count_disjoint = math.comb(
        n - 4,
        K - 4
    )

    partition = (
        count_single * squared_sum
        + count_touching * touching
        + count_disjoint * disjoint
    )

    return partition


# ======================================================================
# FUNKCIJA GRESKE CELE SEDMORKE
#
# w_e = exp(scale * GATv2_score_e)
#
# NLL(S) =
#
# log Z - 2 * log(suma_{e unutar S} w_e)
#
# Gradijent se prenosi kroz:
#
# - svih 741 naucenih grana
# - kombinatornu normalizaciju
# - reprezentacije cvorova
# - dinamicku paznju
# - istorijske poruke izmedju cvorova
# ======================================================================

def structured_losses(
    scores,
    target_edges,
    scale=1.0,
    n=N
):

    weights = torch.exp(
        scores.to(torch.float64)
        * scale
    )

    partition = exact_partition(
        weights,
        n=n
    )

    target_sum = weights.gather(
        1,
        target_edges
    ).sum(
        dim=1
    )

    losses = (
        torch.log(partition)
        - 2.0 * torch.log(target_sum)
    )

    return losses


# ======================================================================
# KREIRANJE MODELA
# ======================================================================

def create_model(
    node_size,
    heads,
    head_size
):

    model = GATv2DistributionModel(
        node_size,
        heads,
        head_size
    )

    return model.to(
        device=DEVICE,
        dtype=MODEL_DTYPE
    )


def create_optimizer(model):

    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )


# ======================================================================
# HRONOLOSKI TRENING
#
# Svaka epoha obuhvata kompletan trening skup.
#
# Sekvencijalni blokovi koriste se samo radi memorije.
#
# Gradijenti svih blokova akumuliraju se pre jednog
# azuriranja parametara po epohi.
#
# Nema slucajnog uzorkovanja.
# Nema mesanja istorijskih redova.
# Nema dropout slojeva.
# ======================================================================

def train_epoch(
    model,
    optimizer,
    dataset,
    train_end
):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss = 0.0

    for start in range(
        0,
        train_end,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            train_end
        )

        nodes = dataset.node_features[
            start:stop
        ]

        edges = dataset.edge_features[
            start:stop
        ]

        sources = dataset.sources[
            start:stop
        ]

        targets = dataset.targets[
            start:stop
        ]

        scores = model(
            nodes,
            edges,
            sources
        )

        losses = structured_losses(
            scores,
            targets,
            scale=1.0
        )

        loss = (
            losses.sum()
            / train_end
        )

        if not torch.isfinite(
            loss
        ).item():

            raise RuntimeError(
                "Neispravan GATv2 trening NLL."
            )

        loss.backward()

        total_loss += float(
            loss.detach().item()
        )

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP
    )

    if not torch.isfinite(
        gradient_norm
    ).item():

        raise RuntimeError(
            "Neispravan GATv2 gradijent."
        )

    optimizer.step()

    return total_loss


# ======================================================================
# TRENIRANJE IZABRANE ARHITEKTURE
# ======================================================================

def train_model(
    dataset,
    train_end,
    parameters
):

    model = create_model(
        dataset.node_size,
        parameters.heads,
        parameters.head_size
    )

    optimizer = create_optimizer(
        model
    )

    for epoch in range(
        1,
        parameters.epochs + 1
    ):

        loss = train_epoch(
            model,
            optimizer,
            dataset,
            train_end
        )

        if DETAILS:

            print(
                f"EPOCH {epoch:02d} | TRAIN NLL {loss:.8f}"
            )

    model.eval()

    return model


# ======================================================================
# EVALUACIJA BLOKA
#
# Parametri modela ostaju zamrznuti.
#
# Svaki graf je napravljen samo iz prethodno dostupne
# istorije odgovarajuceg kola.
# ======================================================================

@torch.no_grad()
def predict_block(
    model,
    dataset,
    start,
    end
):

    model.eval()

    if not 0 <= start < end <= len(dataset.targets):

        raise ValueError(
            "Neispravan evaluacioni interval."
        )

    predictions = []

    for position in range(
        start,
        end,
        BATCH_SIZE
    ):

        stop = min(
            position + BATCH_SIZE,
            end
        )

        scores = model(
            dataset.node_features[
                position:stop
            ],
            dataset.edge_features[
                position:stop
            ],
            dataset.sources[
                position:stop
            ]
        )

        predictions.append(
            scores.to(
                torch.float64
            )
        )

    result = torch.cat(
        predictions,
        dim=0
    )

    if not torch.isfinite(
        result
    ).all().item():

        raise RuntimeError(
            "Neispravan GATv2 regresioni izlaz."
        )

    return result


@torch.no_grad()
def evaluate_nll(
    scores,
    targets,
    scale
):

    losses = structured_losses(
        scores,
        targets,
        scale=scale
    )

    value = float(
        losses.mean().item()
    )

    if not math.isfinite(value) or value < 0.0:

        raise RuntimeError(
            "Neispravan evaluacioni NLL."
        )

    return value


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Biram:
#
# - broj glava paznje
# - velicinu reprezentacije
# - broj epoha
# - intenzitet raspodele
#
# Test ne ucestvuje u izboru parametara.
# ======================================================================

def select_parameters(
    dataset,
    train_end,
    validation_end
):

    best_parameters = None
    best_loss = np.inf

    targets = dataset.targets[
        train_end:validation_end
    ]

    for heads, head_size in ARCHITECTURES:

        model = create_model(
            dataset.node_size,
            heads,
            head_size
        )

        optimizer = create_optimizer(
            model
        )

        for epoch in range(
            1,
            max(EPOCH_CHECKPOINTS) + 1
        ):

            train_loss = train_epoch(
                model,
                optimizer,
                dataset,
                train_end
            )

            if epoch not in EPOCH_CHECKPOINTS:
                continue

            scores = predict_block(
                model,
                dataset,
                train_end,
                validation_end
            )

            for scale in PREDICTION_SCALES:

                validation_loss = evaluate_nll(
                    scores,
                    targets,
                    scale
                )

                if DETAILS:

                    print(
                        f"HEADS {heads} "
                        f"| SIZE {head_size} "
                        f"| EPOCH {epoch:02d} "
                        f"| SCALE {scale:.2f} "
                        f"| TRAIN {train_loss:.8f} "
                        f"| VALID {validation_loss:.8f}"
                    )

                if validation_loss < best_loss:

                    best_loss = validation_loss

                    best_parameters = Parameters(
                        heads=heads,
                        head_size=head_size,
                        epochs=epoch,
                        scale=scale
                    )

            del scores

        del optimizer
        del model

    if best_parameters is None:

        raise RuntimeError(
            "Nije pronadjena validna GATv2 arhitektura."
        )

    return (
        best_parameters,
        float(best_loss)
    )


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Nakon izbora parametara model se ponovo obucava
# na treningu i validaciji.
#
# Test ostaje odvojen od treninga neuronskih parametara.
# ======================================================================

def evaluate_test(
    dataset,
    validation_end,
    parameters
):

    model = train_model(
        dataset,
        validation_end,
        parameters
    )

    scores = predict_block(
        model,
        dataset,
        validation_end,
        len(dataset.targets)
    )

    test_loss = evaluate_nll(
        scores,
        dataset.targets[
            validation_end:
        ],
        parameters.scale
    )

    del scores
    del model

    return test_loss


# ======================================================================
# ZAVRSNO UCENJE
#
# Koristim svih n-1 istorijskih prelaza.
#
# Poslednji graf ukljucuje svih n poznatih kola.
# ======================================================================

def fit_final_distribution(
    dataset,
    parameters
):

    full_size = len(
        dataset.targets
    )

    if full_size != len(dataset.draws) - 1:

        raise RuntimeError(
            "Nepotpuna istorija zavrsnog treninga."
        )

    model = train_model(
        dataset,
        full_size,
        parameters
    )

    with torch.no_grad():

        model.eval()

        scores, attention = model(
            dataset.node_features[-1:],
            dataset.edge_features[-1:],
            dataset.sources[-1:],
            return_attention=True
        )

        attention_sum = attention.sum(
            dim=2
        )

        if not torch.allclose(
            attention_sum,
            torch.ones_like(attention_sum),
            atol=1.0e-6,
            rtol=1.0e-6
        ):

            raise RuntimeError(
                "GATv2 paznja nije normalizovana."
            )

        weights = torch.exp(
            scores.to(torch.float64)
            * parameters.scale
        )

        partition = float(
            exact_partition(
                weights
            )[0].item()
        )

        edge_vector = (
            weights[0]
            .cpu()
            .numpy()
            .copy()
        )

        learned_attention = (
            attention[0]
            .cpu()
            .numpy()
            .copy()
        )

    del model

    if not np.isfinite(partition) or partition <= 0.0:

        raise RuntimeError(
            "Neispravna zavrsna GATv2 normalizacija."
        )

    if not np.all(
        np.isfinite(edge_vector)
    ):

        raise RuntimeError(
            "Neispravne zavrsne tezine grana."
        )

    if np.any(
        edge_vector <= 0.0
    ):

        raise RuntimeError(
            "Nepozitivna tezina grane."
        )

    edge_matrix = np.zeros(
        (N, N),
        dtype=np.float64
    )

    edge_matrix[
        EDGE_I,
        EDGE_J
    ] = edge_vector

    edge_matrix[
        EDGE_J,
        EDGE_I
    ] = edge_vector

    distribution = Distribution(
        edge_weights=edge_matrix,
        partition=partition
    )

    return (
        distribution,
        learned_attention
    )


# ======================================================================
# VEROVATNOCA JEDNE SEDMORKE
# ======================================================================

def combination_probability(
    distribution,
    numbers
):

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    n = len(
        distribution.edge_weights
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    if indices.min() < 0 or indices.max() >= n:

        raise ValueError(
            "Broj van prostora modela."
        )

    weights = distribution.edge_weights[
        indices[DRAW_I],
        indices[DRAW_J]
    ]

    edge_sum = float(
        weights.sum()
    )

    probability = (
        edge_sum ** 2
        / distribution.partition
    )

    if not np.isfinite(probability):

        raise RuntimeError(
            "Neispravna verovatnoca sedmorke."
        )

    if probability <= 0.0 or probability > 1.0 + 1.0e-10:

        raise RuntimeError(
            "Verovatnoca van dozvoljenog intervala."
        )

    return probability


# ======================================================================
# PROVERA NEXT KOMBINACIJE
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(
        K - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return False

    return True


# ======================================================================
# PETOCLANI PODGRAFOVI
#
# Svaku sedmorku predstavljam kao:
#
# a < b < c < d < e < f < g
#
# Prvih pet cvorova formira kompletan podgraf sa 10 grana.
#
# Sesti cvor dodaje 5 grana.
#
# Sedmi cvor dodaje 6 grana.
#
# Ukupno:
#
# 10 + 5 + 6 = 21
#
# Petoclani podgrafovi su sortirani prema najvecem
# elementu radi efikasnog prosirivanja.
# ======================================================================

@lru_cache(maxsize=4)
def five_node_subgraphs(n):

    if n < K:

        raise ValueError(
            "Premali graf za sedmorku."
        )

    count = math.comb(
        n - 2,
        5
    )

    prefixes = np.empty(
        (count, 5),
        dtype=np.int16
    )

    position = 0

    for largest in range(
        4,
        n - 2
    ):

        for first_four in combinations(
            range(largest),
            4
        ):

            prefixes[position, :4] = first_four

            prefixes[position, 4] = largest

            position += 1

    if position != count:

        raise RuntimeError(
            "Nepotpuna enumeracija petoclanih podgrafova."
        )

    prefixes.setflags(
        write=False
    )

    return prefixes


FIVE_PAIRS = tuple(
    combinations(
        range(5),
        2
    )
)


# ======================================================================
# SKOR PETOCLANOG PODGRAFA
# ======================================================================

def five_node_scores(
    edge_weights,
    prefixes
):

    scores = np.zeros(
        len(prefixes),
        dtype=np.float64
    )

    for first, second in FIVE_PAIRS:

        scores += edge_weights[
            prefixes[:, first],
            prefixes[:, second]
        ]

    return scores


# ======================================================================
# EXACT COMPLETE SUBGRAPH MAP
#
# Obradjuju se sve sedmorke.
#
# Svaka sedmorka se pojavljuje tacno jednom.
#
# Zbir verovatnoca se racuna pre primene NEXT ogranicenja.
#
# Time nezavisno proveravam analiticku normalizaciju.
# ======================================================================

def exact_graph_map(
    distribution
):

    weights = distribution.edge_weights

    n = len(weights)

    prefixes = five_node_subgraphs(
        n
    )

    expected = math.comb(
        n,
        K
    )

    evaluated = 0

    accumulated_score = 0.0

    best_score = -1.0
    best_combination = None

    unrestricted_score = -1.0
    unrestricted_combination = None

    optimal_count = 0

    for start in range(
        0,
        len(prefixes),
        MAP_BLOCK_SIZE
    ):

        stop = min(
            start + MAP_BLOCK_SIZE,
            len(prefixes)
        )

        block = prefixes[
            start:stop
        ]

        base_scores = five_node_scores(
            weights,
            block
        )

        # ----------------------------------------------------------
        # Prvih pet brojeva ne sme biti uzastopno.
        #
        # Ovaj uslov se koristi samo za NEXT maksimum.
        # ----------------------------------------------------------

        prefix_valid = (
            block[:, 4]
            - block[:, 0]
            > 4
        )

        first_sixth = max(
            5,
            int(block[0, 4]) + 1
        )

        for sixth in range(
            first_sixth,
            n - 1
        ):

            limit = math.comb(
                sixth,
                5
            )

            active_count = (
                min(stop, limit)
                - start
            )

            if active_count <= 0:
                continue

            active = block[
                :active_count
            ]

            # ------------------------------------------------------
            # Dodavanje sestog cvora.
            # ------------------------------------------------------

            six_scores = base_scores[
                :active_count
            ].copy()

            for position in range(5):

                six_scores += weights[
                    active[:, position],
                    sixth
                ]

            six_valid = (
                prefix_valid[:active_count]
                &
                (
                    sixth
                    - active[:, 1]
                    > 4
                )
            )

            # ------------------------------------------------------
            # Dodavanje sedmog cvora.
            # ------------------------------------------------------

            for seventh in range(
                sixth + 1,
                n
            ):

                edge_sums = (
                    six_scores
                    + weights[sixth, seventh]
                )

                for position in range(5):

                    edge_sums += weights[
                        active[:, position],
                        seventh
                    ]

                scores = (
                    edge_sums ** 2
                )

                if not np.all(
                    np.isfinite(scores)
                ):

                    raise RuntimeError(
                        "Neispravni skorovi podgrafova."
                    )

                accumulated_score += float(
                    scores.sum(
                        dtype=np.float64
                    )
                )

                evaluated += active_count

                # --------------------------------------------------
                # Maksimum bez NEXT ogranicenja.
                # --------------------------------------------------

                raw_index = int(
                    np.argmax(scores)
                )

                raw_score = float(
                    scores[raw_index]
                )

                if raw_score > unrestricted_score:

                    unrestricted_score = raw_score

                    unrestricted_combination = (
                        tuple(
                            int(value)
                            for value in active[raw_index]
                        )
                        + (sixth, seventh)
                    )

                # --------------------------------------------------
                # Provera poslednjeg prozora od pet brojeva.
                # --------------------------------------------------

                valid = (
                    six_valid
                    &
                    (
                        seventh
                        - active[:, 2]
                        > 4
                    )
                )

                if not np.any(valid):
                    continue

                if valid[raw_index]:

                    candidate_index = raw_index

                else:

                    masked = np.where(
                        valid,
                        scores,
                        -1.0
                    )

                    candidate_index = int(
                        np.argmax(masked)
                    )

                candidate_score = float(
                    scores[candidate_index]
                )

                if candidate_score > best_score:

                    best_score = candidate_score

                    best_combination = (
                        tuple(
                            int(value)
                            for value in active[
                                candidate_index
                            ]
                        )
                        + (sixth, seventh)
                    )

                    optimal_count = int(
                        np.count_nonzero(
                            valid
                            & (scores == best_score)
                        )
                    )

                elif candidate_score == best_score:

                    optimal_count += int(
                        np.count_nonzero(
                            valid
                            & (scores == best_score)
                        )
                    )

    # --------------------------------------------------------------
    # Provera potpunosti pretrage.
    # --------------------------------------------------------------

    if evaluated != expected:

        raise RuntimeError(
            f"Nepotpuna MAP pretraga: "
            f"{evaluated} umesto {expected}."
        )

    # --------------------------------------------------------------
    # Provera ukupne verovatnoce svih sedmorki.
    # --------------------------------------------------------------

    total_mass = (
        accumulated_score
        / distribution.partition
    )

    if not np.isclose(
        total_mass,
        1.0,
        atol=1.0e-9,
        rtol=1.0e-9
    ):

        raise RuntimeError(
            f"Neispravna ukupna masa: "
            f"{total_mass:.14f}."
        )

    if best_combination is None:

        raise RuntimeError(
            "Nije pronadjen dozvoljeni GATv2 maksimum."
        )

    if not valid_next_numbers(
        best_combination,
        n=n
    ):

        raise RuntimeError(
            "GATv2 MAP krsi NEXT pravila."
        )

    best_probability = (
        best_score
        / distribution.partition
    )

    unrestricted_probability = (
        unrestricted_score
        / distribution.partition
    )

    reconstructed = combination_probability(
        distribution,
        best_combination
    )

    if not np.isclose(
        reconstructed,
        best_probability,
        atol=1.0e-20,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Direktna i optimizovana verovatnoca "
            "nisu saglasne."
        )

    if best_probability > (
        unrestricted_probability
        * (1.0 + 1.0e-10)
    ):

        raise RuntimeError(
            "Ograniceni maksimum je veci "
            "od globalnog maksimuma."
        )

    return (
        best_combination,
        best_probability,
        total_mass,
        unrestricted_combination,
        unrestricted_probability,
        optimal_count
    )


# ======================================================================
# NEZAVISNA PROVERA KOMBINATORNE NORMALIZACIJE
#
# Mali deterministicki graf sa 12 cvorova.
#
# Direktno enumerisem sve sedmorke i proveravamo:
#
# 1. Partition funkciju.
# 2. Ukupnu verovatnocu.
# 3. Globalni maksimum.
# 4. Dozvoljeni NEXT maksimum.
# ======================================================================

def verify_exact_model():

    n = 12

    i, j = np.triu_indices(
        n,
        k=1
    )

    vector = np.exp(
        0.35
        * np.sin(
            (i + 1.0)
            * (j + 2.0)
            / 11.0
        )
    )

    weights = np.zeros(
        (n, n),
        dtype=np.float64
    )

    weights[i, j] = vector
    weights[j, i] = vector

    partition = float(
        exact_partition(
            torch.as_tensor(
                vector[None, :],
                dtype=torch.float64
            ),
            n=n
        )[0].item()
    )

    distribution = Distribution(
        edge_weights=weights,
        partition=partition
    )

    direct_mass = 0.0
    direct_maximum = -1.0
    unrestricted_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        probability = combination_probability(
            distribution,
            subset
        )

        direct_mass += probability

        unrestricted_maximum = max(
            unrestricted_maximum,
            probability
        )

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolna grafovska raspodela "
            "nije normalizovana."
        )

    (
        _,
        optimized_probability,
        optimized_mass,
        _,
        optimized_unrestricted,
        _
    ) = exact_graph_map(
        distribution
    )

    if not np.isclose(
        optimized_mass,
        direct_mass,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna normalizacija podgrafova."
        )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Pogresan dozvoljeni GATv2 maksimum."
        )

    if not np.isclose(
        optimized_unrestricted,
        unrestricted_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Pogresan globalni GATv2 maksimum."
        )


# ======================================================================
# PROVERA GRADIJENTA ZAJEDNICKE RASPODELE
#
# Automatsku diferencijaciju uporedjujem 
# sa centralnom konacnom razlikom.
# ======================================================================

def verify_gradient():

    n = 10

    first, second = np.triu_indices(
        n,
        k=1
    )

    edge_count = len(first)

    lookup = np.full(
        (n, n),
        -1,
        dtype=np.int64
    )

    lookup[
        first,
        second
    ] = np.arange(
        edge_count
    )

    target_draw = np.asarray(
        [0, 1, 3, 4, 6, 8, 9],
        dtype=np.int64
    )

    target_edges = lookup[
        target_draw[DRAW_I],
        target_draw[DRAW_J]
    ]

    targets = torch.as_tensor(
        target_edges[None, :],
        dtype=torch.long
    )

    indices = torch.arange(
        edge_count,
        dtype=torch.float64
    )

    scores = (
        0.30
        * torch.sin(
            indices * 0.71
        )
    ).reshape(
        1,
        edge_count
    )

    scores.requires_grad_(True)

    loss = structured_losses(
        scores,
        targets,
        scale=0.80,
        n=n
    ).mean()

    analytical = torch.autograd.grad(
        loss,
        scores
    )[0]

    step = 1.0e-5

    with torch.no_grad():

        for index in range(edge_count):

            positive = scores.detach().clone()
            negative = scores.detach().clone()

            positive[0, index] += step
            negative[0, index] -= step

            positive_loss = structured_losses(
                positive,
                targets,
                scale=0.80,
                n=n
            ).item()

            negative_loss = structured_losses(
                negative,
                targets,
                scale=0.80,
                n=n
            ).item()

            numerical = (
                positive_loss
                - negative_loss
            ) / (2.0 * step)

            exact = float(
                analytical[
                    0,
                    index
                ].item()
            )

            if not np.isclose(
                numerical,
                exact,
                atol=1.0e-7,
                rtol=1.0e-6
            ):

                raise RuntimeError(
                    "Neispravan gradijent grafovske raspodele."
                )


# ======================================================================
# PROVERA JEDNAKIH TEZINA
#
# Ako svaka grana ima tezinu jedan:
#
# skor svake sedmorke je 21**2.
#
# Z = C(39,7) * 21**2
#
# Ovo je samo matematicka kontrola granicnog slucaja.
# ======================================================================

def verify_equal_weights():

    weights = torch.ones(
        (1, N_EDGES),
        dtype=torch.float64
    )

    partition = float(
        exact_partition(
            weights
        )[0].item()
    )

    expected = (
        TOTAL_COMBINATIONS
        * DRAW_EDGES ** 2
    )

    if not np.isclose(
        partition,
        expected,
        atol=1.0e-6,
        rtol=1.0e-12
    ):

        raise RuntimeError(
            "Neispravna kontrola jednakih tezina."
        )


# ======================================================================
# PROVERA GATv2 PAZNJE
#
# Promena redosleda sedam izvora ne sme promeniti
# konacne regresione skorove, ako se istovremeno
# promene odgovarajuce karakteristike grana.
#
# Dodatno proveravam da gradijent prolazi
# kroz nauceni mehanizam paznje.
# ======================================================================

def verify_attention():

    node_size = 12

    model = create_model(
        node_size,
        heads=2,
        head_size=6
    )

    model.eval()

    node_values = torch.arange(
        2 * N * node_size,
        dtype=MODEL_DTYPE
    ).reshape(
        2,
        N,
        node_size
    )

    nodes = torch.sin(
        node_values * 0.073
    )

    edge_values = torch.arange(
        2 * N * K * EDGE_FEATURES,
        dtype=MODEL_DTYPE
    ).reshape(
        2,
        N,
        K,
        EDGE_FEATURES
    )

    edges = torch.cos(
        edge_values * 0.041
    )

    sources = torch.tensor(
        [
            [0, 3, 7, 12, 18, 25, 36],
            [1, 5, 9, 14, 20, 28, 38]
        ],
        dtype=torch.long
    )

    scores, attention = model(
        nodes,
        edges,
        sources,
        return_attention=True
    )

    attention_sum = attention.sum(
        dim=2
    )

    if not torch.allclose(
        attention_sum,
        torch.ones_like(
            attention_sum
        ),
        atol=1.0e-6,
        rtol=1.0e-6
    ):

        raise RuntimeError(
            "Neispravna GATv2 normalizacija paznje."
        )

    permutation = torch.tensor(
        [6, 4, 2, 0, 5, 3, 1],
        dtype=torch.long
    )

    with torch.no_grad():

        reordered = model(
            nodes,
            edges[:, :, permutation, :],
            sources[:, permutation]
        )

    if not torch.allclose(
        scores.detach(),
        reordered,
        atol=2.0e-6,
        rtol=2.0e-6
    ):

        raise RuntimeError(
            "Redosled izvora menja GATv2 predikciju."
        )

    targets = torch.as_tensor(
        np.stack(
            (
                EDGE_INDEX[
                    sources[0].numpy()[DRAW_I],
                    sources[0].numpy()[DRAW_J]
                ],
                EDGE_INDEX[
                    sources[1].numpy()[DRAW_I],
                    sources[1].numpy()[DRAW_J]
                ]
            )
        ),
        dtype=torch.long
    )

    loss = structured_losses(
        scores,
        targets
    ).mean()

    gradient = torch.autograd.grad(
        loss,
        model.graph_attention.attention_vector
    )[0]

    if not torch.isfinite(
        gradient
    ).all().item():

        raise RuntimeError(
            "Neispravan gradijent GATv2 paznje."
        )

    if float(
        torch.linalg.vector_norm(
            gradient
        ).item()
    ) <= EPS:

        raise RuntimeError(
            "Funkcija greske ne utice na GATv2 paznju."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    dataset = prepare_dataset(
        draws
    )

    size = len(
        dataset.targets
    )

    train_end = int(
        size * TRAIN_RATIO
    )

    validation_end = int(
        size
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        0 < train_end
        < validation_end
        < size
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        dataset,
        train_end,
        validation_end
    )

    # --------------------------------------------------------------
    # NEZAVISNI TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        dataset,
        validation_end,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE NA CELOJ ISTORIJI
    # --------------------------------------------------------------

    distribution, attention = fit_final_distribution(
        dataset,
        parameters
    )

    active_weights = distribution.edge_weights[
        EDGE_I,
        EDGE_J
    ]

    edge_spread = float(
        np.ptp(
            active_weights
        )
    )

    if edge_spread <= EPS:

        raise RuntimeError(
            "GATv2 je proizveo degenerisanu raspodelu grana."
        )

    # --------------------------------------------------------------
    # EXACT COMPLETE SUBGRAPH MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        total_mass,
        unrestricted,
        unrestricted_probability,
        optimal_count
    ) = exact_graph_map(
        distribution
    )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    if optimal_count > 1:

        print(
            f"JEDNAKI MAP MAKSIMUMI | {optimal_count}"
        )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {size}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | {validation_end - train_end}"
        )

        print(
            f"TEST       | {size - validation_end}"
        )

        print(
            f"HEADS      | {parameters.heads}"
        )

        print(
            f"HEAD SIZE  | {parameters.head_size}"
        )

        print(
            f"EPOCHS     | {parameters.epochs}"
        )

        print(
            f"SCALE      | {parameters.scale:.6f}"
        )

        print(
            f"NODE INPUT | {dataset.node_size}"
        )

        print(
            f"EDGE INPUT | {EDGE_FEATURES}"
        )

        print(
            f"GRANE      | {N_EDGES}"
        )

        print(
            f"EDGE RANGE | {edge_spread:.12f}"
        )

        print(
            f"PARTITION  | {distribution.partition:.12e}"
        )

        print(
            f"MASA       | {total_mass:.12f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        entropy = -np.sum(
            attention
            * np.log(
                np.maximum(
                    attention,
                    1.0e-30
                )
            ),
            axis=1
        )

        print(
            f"ATT ENTROPY| {entropy.mean():.10f}"
        )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(number) + 1
                for number in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    result = ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        edge_weights=distribution.edge_weights.copy(),
        attention=attention.copy(),
        partition=distribution.partition
    )

    del dataset

    return result


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Zajednicko skaliranje svih tezina grana ne menja
# normalizovanu raspodelu.
#
# Zato poredimo tezine podeljene korenom partition funkcije.
#
# Ako su normalizovane grane jednake, jednake su i
# verovatnoce svih sedmorki.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        first_normalized = (
            first.edge_weights
            / math.sqrt(first.partition)
        )

        second_normalized = (
            second.edge_weights
            / math.sqrt(second.partition)
        )

        same_distribution = np.allclose(
            first_normalized,
            second_normalized,
            atol=1.0e-14,
            rtol=1.0e-10
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif same_distribution:

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "istu grafovsku raspodelu."
            )

        else:

            print(
                "Razlicite GATv2 raspodele imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            edge_difference = float(
                np.linalg.norm(
                    first_normalized
                    - second_normalized
                )
            )

            print(
                f"EDGE DIFF  | {edge_difference:.12e}"
            )

            print(
                f"P1         | {first.next_probability:.14e}"
            )

            print(
                f"P2         | {second.next_probability:.14e}"
            )

            if (
                first.attention.shape
                == second.attention.shape
            ):

                attention_difference = float(
                    np.linalg.norm(
                        first.attention
                        - second.attention
                    )
                )

                print(
                    f"ATT DIFF   | {attention_difference:.12e}"
                )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("ML GATv2 V1")
    print("Dynamic Graph Attention | Multi-Head Message Passing")
    print("21-Edge Joint Distribution | Exact Global MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # Interne deterministicke matematicke provere.
    # --------------------------------------------------------------

    verify_equal_weights()

    verify_exact_model()

    verify_gradient()

    verify_attention()

    if DETAILS:

        print(
            f"PYTORCH    | {torch.__version__}"
        )

        print(
            f"DEVICE     | {DEVICE}"
        )

        print(
            f"THREADS    | {torch.get_num_threads()}"
        )

        print(
            f"CVOROVI    | {N}"
        )

        print(
            f"GRANE      | {N_EDGES}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)



# ======================================================================
# MAIN
# ======================================================================

def main():

    # ==================================================================
    # CSV FAJLOVI
    # ==================================================================



    FILES = (
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
    )



    print("=" * 66)
    print("ML GATv2 V1")
    print("Dynamic Graph Attention | Multi-Head Message Passing")
    print("21-Edge Joint Distribution | Exact Global MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # PROVERA CSV FAJLOVA
    # --------------------------------------------------------------

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl ne postoji: {path}"
            )

    # --------------------------------------------------------------
    # Interne deterministicke matematicke provere.
    # --------------------------------------------------------------

    verify_equal_weights()

    verify_exact_model()

    verify_gradient()

    verify_attention()

    if DETAILS:

        print(
            f"PYTORCH    | {torch.__version__}"
        )

        print(
            f"DEVICE     | {DEVICE}"
        )

        print(
            f"THREADS    | {torch.get_num_threads()}"
        )

        print(
            f"CVOROVI    | {N}"
        )

        print(
            f"GRANE      | {N_EDGES}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
ML GATv2 V1
Dynamic Graph Attention | Multi-Head Message Passing
21-Edge Joint Distribution | Exact Global MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54868519
TEST       | NLL 16.54837675
NEXT       | 06 08 15 17 20 35 39

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54602208
TEST       | NLL 16.55283043
NEXT       | 02 09 12 17 24 25 26

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54872631
TEST       | NLL 16.54854089
NEXT       | 01 04 08 09 13 19 34

==================================================================
"""



"""
GATv2 (Graph Attention Network v2) 

- Svaki od 39 brojeva predstavlja jedan čvor grafa.
- Dinamički mehanizam pažnje uči značaj veza za svaki pojedinačni broj.
- Omogućava modelovanje promenljivih odnosa između istorijskih kola.
- Višestruke glave pažnje mogu učiti različite vrste zavisnosti.
- Pogodan je za mali graf i M1 sa 16 GB RAM-a.

Glavna prednost GATv2 jeste dinamička pažnja uslovljena čvorom koji prima informacije.

Za NEXT konstruisao sam dinamički istorijski graf sa zajedničkom raspodelom sedmorke i egzaktnom optimizacijom kombinacije.


Graph Machine Learning

- Dinamički graf sa 39 čvorova.
- GATv2 sa višestrukim glavama pažnje.
- Učenje usmerenih istorijskih prelaza i međusobnih veza brojeva.
- Zajednička raspodela sedmorke zasnovana na svih 21 parova.
- Egzaktna kombinatorna normalizacija.
- Egzaktni NEXT maksimum preko svih 15.380.937 kombinacija.

Implementacija koristi PyTorch i NumPy. 
GATv2 je implementiran direktno, prema matematičkoj strukturi GATv2Conv, bez dodatne instalacije PyTorch Geometric.


Posebnost V1: GATv2 uči koliko je svaki prethodni broj značajan za svakog od 39 kandidata. 

Ugrađene su provere gradijenta, dinamičke pažnje, normalizacije i globalnog maksimuma.
"""
