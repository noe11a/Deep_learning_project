import torch
import torch.nn as nn
import torch.nn.functional as F

from model import NoiseEmbedding
#ajout du choix entre affine et additive ; commentaires ''' long (à supprimer quand bien compris)

class CondBatchNorm2d(nn.Module):
# nb_channels = nb de canaux des activations internes du réseau (dans self.conv_in) (= ce qu'on souhaite normaliser)
#cond_channels = dim du vecteur d'embedding du bruit (pas besoin d'être égal à nb channels)
    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()
        # Normalisation sans paramètres affines internes
        self.norm = nn.BatchNorm2d(nb_channels, affine=False)
        '''facteur multiplicatif g et décalage additif b (y = gx^+ b), on calcule ns même si dessous
        nn.Linear : z = Wc + b (reçoit vecteur de dim cond_channels, retourne vecteur dim 2*nb_channels) --> pq 2C ? (pcq g(cnoise) et b(cnoise))'''
        # Prédit delta_gamma et beta à partir de la condition
        self.affine = nn.Linear(cond_channels, 2 * nb_channels)
        '''initialisation slmt de la couche des corrections conditionnelles à 0 : (pas conv ou autres parties du modèle)
        donc au premier passage, sortie dépend pas de cond. (init : z=Wc+b avec W=0 et b=0, donc z=0)
        donc sortie : delta_gamma = 0, beta = 0 (donc = self_norm(x))
        donc réseau apprend progressiv. des modul utiles (pas de modulations aléatoires dès le début) (notebook parle de init des conv2 et conv_out)'''
        # Commencer avec gamma = 1 et beta = 0
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    '''x = activations à nromaliser ; cond in R^Bx128 (niveaux de bruits des images)
    renvoit d'un tenseur mm dim que x puisque conv suivantes attendent encore 64 canaux'''
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        '''self.affine(cond) = tranfo linéaire z = W cond + b
        .chunk(2, dim=1) = coupe tenseur 2 parties le long de la dim 1 (1ere pour delta_gamma, 2ème pour beta)'''
        # [B,D] -> [B,2*C] -> 2 tenseurs [B,C]
        delta_gamma, beta = self.affine(cond).chunk(2, dim=1)
        # [B,C] -> [B,C,1,1]
        delta_gamma = delta_gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        '''soit gamma initialisé à 1 (formule de noella), soit delta_gamma, initialisé à 0 (et du coup gamma = 1 + deltagamma)
        on normalise d'abord les activations (self_norm(x) et pas x)'''
        #BatchNorm puis modulation dépendant du bruit
        x_norm = self.norm(x)
        gamma = 1 + delta_gamma

        return gamma*x_norm + beta

class AdditiveBatchNorm2d(nn.Module):

    def __init__(self, nb_channels: int, cond_channels: int) -> None:
        super().__init__()

        self.norm = nn.BatchNorm2d(nb_channels)
        self.proj = nn.Linear(cond_channels, nb_channels)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor
    ) -> torch.Tensor:

        bias = self.proj(cond)
        bias = bias[:, :, None, None]

        return self.norm(x) + bias

# transforme activations de l'image en utilisant la condition
class CondResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, cond_channels: int, conditioning: str = "affine") -> None:
        super().__init__()
        if conditioning == "affine":
            norm_class = CondBatchNorm2d

        elif conditioning == "additive":
            norm_class = AdditiveBatchNorm2d

        else:
            raise ValueError(f"Conditionnement inconnu : {conditioning}")
        self.norm1 = norm_class(nb_channels, cond_channels)
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, padding=1)
        self.norm2 = norm_class(nb_channels, cond_channels)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.relu(self.norm1(x, cond)))
        y = self.conv2(F.relu(self.norm2(y, cond)))
        return x + y


class CondModel(nn.Module):
    """Même interface que model.Model ; c_noise est utilisé à chaque bloc."""
# image_channels = nb de canaux de l'img d'entrée et de sortie (1) ; nb_channels = nb de canaux de représentation internes (64)
# num_block = nb de blocks résiduels succesifs (4) ; cond_channels = dim du vecteur d'embedding du bruit (128)
    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        num_blocks: int,
        cond_channels: int,
        conditioning: str = "affine"
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(cond_channels)
        # conv in : transforme l'img en une représentation intermédiaire + riche
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=3, padding=1)
        # création de blocks résiduels (mm structure mm pas les mm poids !!)
        self.blocks = nn.ModuleList([
            CondResidualBlock(nb_channels, cond_channels, conditioning)
            for _ in range(num_blocks)
        ])
        # transfo dans un tenseur de mm taille que l'img originale :
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=3, padding=1)

    # noisy_input = img bruitées préconditionnées par c_in ; c_noise = niveau de bruit transformés
    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)  # [B, cond_channels]
        x = self.conv_in(noisy_input)
        for block in self.blocks:
            x = block(x, cond)
        return self.conv_out(x)