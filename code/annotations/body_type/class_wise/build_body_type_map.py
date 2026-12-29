#!/usr/bin/env python3
"""
Build canonical 8-class body type mappings for a vehicle Make/Model label map.

Reads `run6/label_map_final.json` (1,593 classes) by default and generates:
  - `body_type/data/body_type_map_1593.json`: {class_name -> body_type_name} + index metadata
  - `body_type/data/body_type_proj_1593.npy`: float32 [N, 8] one-hot projection matrix
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from taxonomy import BODY_TYPE_TO_IDX, BODY_TYPES, NUM_BODY_TYPES, normalize_body_type


SCRIPT_DIR = Path(__file__).resolve().parent
MOBILENET_DIR = SCRIPT_DIR.parent.parent.parent
DEFAULT_LABEL_MAP = MOBILENET_DIR / "run6" / "label_map_final.json"
DEFAULT_OUT_DIR = SCRIPT_DIR / "data"


# Ordered keyword rules (most specific first) for Make/Model -> canonical body type
_MODEL_KEYWORD_RULES = [
    ("convertible", [
        r"\bconvertible\b", r"\bcabriolet\b", r"\bcabrio\b", r"\broadster\b",
        r"\bspider\b", r"\bspyder\b", r"\btarga\b", r"\bdrophead\b",
        r"\bmiata\b", r"\bmx-5\b", r"\bz3\b", r"\bz4\b", r"\bz8\b", r"\bboxster\b",
        r"\bslk\b", r"\bslc\b", r"\bs2000\b", r"\bdel sol\b", r"\bsolstice\b",
        r"\bsky\b", r"\bbarchetta\b", r"\bcalifornia\b", r"\bportofino\b",
        r"\broma spider\b", r"\b124 spider\b", r"\bcascada\b", r"\beos\b",
        r"\bbeat\b", r"\bcopen\b", r"\bmr-s\b", r"\bmr2 spyder\b", r"\bfigaro\b",
    ]),
    ("pickup", [
        r"\bpickup\b", r"\bpick-up\b", r"\btruck\b", r"\bf-150\b", r"\bf-250\b",
        r"\bf-350\b", r"\bf-450\b", r"\bf150\b", r"\bf250\b", r"\bf350\b",
        r"\bsilverado\b", r"\bsierra\b", r"\btacoma\b", r"\btundra\b", r"\bhilux\b",
        r"\branger\b", r"\bmaverick\b", r"\bcolorado\b", r"\bcanyon\b",
        r"\bfrontier\b", r"\bnavara\b", r"\btitan\b", r"\bnp300\b", r"\bd-max\b",
        r"\btriton\b", r"\bl200\b", r"\bamarok\b", r"\bgladiator\b", r"\bridgeline\b",
        r"\bavalanche\b", r"\bblackwood\b", r"\bmark lt\b", r"\bdakota\b",
        r"\bram\b", r"\bbaja\b", r"\bbrat\b", r"\bacty\b", r"\bcarry\b",
        r"\bsambar\b", r"\belf\b", r"\bdyna\b", r"\btoyoace\b", r"\bcabstar\b",
        r"\batlas\b", r"\blobo\b", r"\bstrada\b", r"\bsaveiro\b", r"\bmontana\b",
        r"\btoro\b", r"\bsanta cruz\b", r"\bcybertruck\b", r"\bc/k\b", r"\bc_k\b",
        r"\bc10\b", r"\bk10\b", r"\bs-10\b", r"\bs10\b", r"\bs15\b", r"\bsyclone\b",
        r"\bsonom\w*\b", r"\bhombre\b", r"\bt-100\b", r"\bt100\b", r"\b520\b",
        r"\b620\b", r"\b720\b", r"\bd21\b", r"\bhardbody\b", r"\bpu\b",
    ]),
    ("van", [
        r"\bvan\b", r"\bminivan\b", r"\bmpv\b", r"\bminibus\b", r"\bbus\b",
        r"\btransporter\b", r"\bcaravelle\b", r"\bmultivan\b", r"\bkombi\b",
        r"\beurovan\b", r"\btransit\b", r"\btourneo\b", r"\bsprinter\b",
        r"\bvito\b", r"\bviano\b", r"\bmetris\b", r"\bcitan\b", r"\bmarco polo\b",
        r"\bodyssey\b", r"\bsienna\b", r"\bquest\b", r"\bpacifica\b",
        r"\bvoyager\b", r"\btown\s*&\s*country\b", r"\bcaravan\b",
        r"\bcarnival\b", r"\bsedona\b", r"\bhiace\b", r"\balphard\b",
        r"\bvellfire\b", r"\bnoah\b", r"\bvoxy\b", r"\besquire\b", r"\bestima\b",
        r"\bprevia\b", r"\bsienna\b", r"\bserena\b", r"\belgrand\b", r"\bnv\d*\b",
        r"\bberlingo\b", r"\bpartner\b", r"\brifter\b", r"\btraveller\b",
        r"\bexpert\b", r"\bboxer\b", r"\bducato\b", r"\bdoblo\b", r"\bscudo\b",
        r"\bfiorino\b", r"\bkangoo\b", r"\btrafic\b", r"\bmaster\b",
        r"\bespace\b", r"\bscenic\b", r"\bzafira\b", r"\bmeriva\b", r"\bcombo\b",
        r"\bvivaro\b", r"\bmovano\b", r"\bcaddy\b", r"\bsharan\b", r"\btouran\b",
        r"\bgalaxy\b", r"\bs-max\b", r"\bc-max\b", r"\bb-max\b",
        r"\bstepwgn\b", r"\bfreed\b", r"\belysion\b", r"\bdelica\b", r"\bexpress\b",
        r"\bsavana\b", r"\beconoline\b", r"\be-\d{3}\b", r"\be\d{3}\b",
        r"\bastro\b", r"\bsafari\b", r"\buplander\b", r"\bventure\b",
        r"\bsilhouette\b", r"\btrans sport\b", r"\bmontana\b", r"\bterraza\b",
        r"\broutan\b", r"\brondo\b", r"\bcarens\b", r"\bmazda5\b", r"\bpremacy\b",
        r"\bmpv\b", r"\btrax\b", r"\bcoaster\b", r"\broza\b", r"\bcivilian\b",
        r"\batero\b", r"\baero\b", r"\bcounty\b", r"\bmighty\b",
    ]),
    ("wagon", [
        r"\bwagon\b", r"\bestate\b", r"\btouring\b", r"\bcombi\b", r"\bavant\b",
        r"\bvariant\b", r"\ballroad\b", r"\bshooting brake\b", r"\boutback\b",
        r"\blevorg\b", r"\bv40\b", r"\bv50\b", r"\bv60\b", r"\bv70\b", r"\bv90\b",
        r"\bclubman\b", r"\bmagnum\b", r"\bnomad\b", r"\bfielder\b", r"\bprobox\b",
        r"\bsucceed\b", r"\bcaldina\b", r"\bstagea\b", r"\bwingroad\b",
        r"\bad\b", r"\bavenir\b", r"\bexpert\b", r"\bairwave\b", r"\bshuttle\b",
        r"\bfit shuttle\b", r"\bstream\b", r"\bjade\b", r"\barteon\b",
        r"\bsportwagen\b", r"\bcountry tourer\b",
    ]),
    ("coupe", [
        r"\bcoupe\b", r"\bcoupé\b", r"\bfastback\b", r"\bgt\b", r"\bgt-r\b",
        r"\bgtr\b", r"\b911\b", r"\bcayman\b", r"\b718\b", r"\b918\b", r"\b924\b",
        r"\b928\b", r"\b944\b", r"\b968\b", r"\b356\b", r"\bcarrera\b",
        r"\bmustang\b", r"\bcamaro\b", r"\bcorvette\b", r"\bchallenger\b",
        r"\bviper\b", r"\bbrz\b", r"\b86\b", r"\bgr86\b", r"\bft-86\b",
        r"\bsupra\b", r"\bcelica\b", r"\bmr2\b", r"\b350z\b", r"\b370z\b",
        r"\b300zx\b", r"\b240sx\b", r"\b200sx\b", r"\b180sx\b", r"\bsilvia\b",
        r"\bfairlady\b", r"\bnsx\b", r"\bprelude\b", r"\bcr-z\b", r"\bcrx\b",
        r"\bintegra\b", r"\brsx\b", r"\btt\b", r"\br8\b", r"\bs5\b", r"\ba5\b",
        r"\b4 series\b", r"\b6 series\b", r"\b8 series\b", r"\bm2\b", r"\bm4\b",
        r"\bm6\b", r"\bm8\b", r"\brc\b", r"\blc\b", r"\blfa\b", r"\bsc\b",
        r"\beclipse\b", r"\b3000gt\b", r"\bgto\b", r"\bfiero\b", r"\bfirebird\b",
        r"\btrans am\b", r"\bgto\b", r"\btiburon\b", r"\bveloster\b", r"\bgenes\w* coupe\b",
        r"\bf-type\b", r"\bxk\b", r"\bxkr\b", r"\bdb\d+\b", r"\bvantage\b",
        r"\bvanquish\b", r"\bvalkyrie\b", r"\b458\b", r"\b488\b", r"\bf8\b",
        r"\b296\b", r"\b812\b", r"\bf12\b", r"\bf40\b", r"\bf50\b", r"\benzoa?\b",
        r"\b360\b", r"\bf430\b", r"\bf355\b", r"\b575m\b", r"\b599\b", r"\b612\b",
        r"\bgallardo\b", r"\bhuracan\b", r"\baventador\b", r"\bmurciélago\b",
        r"\bdiablo\b", r"\bcountach\b", r"\brevuelto\b", r"\brcz\b", r"\b4c\b",
        r"\b8c\b", r"\bgtv\b", r"\bbrera\b", r"\bmontreal\b", r"\bs\.?z\.?\b",
        r"\bdelorean\b", r"\bcrossfire\b", r"\bprowler\b", r"\btc\b",
    ]),
    ("suv", [
        r"\bsuv\b", r"\bcrossover\b", r"\b4x4\b", r"\bcr-v\b", r"\bhr-v\b",
        r"\bbr-v\b", r"\bwr-v\b", r"\bzr-v\b", r"\bpassport\b", r"\bpilot\b",
        r"\belement\b", r"\brav4\b", r"\bhighlander\b", r"\b4runner\b",
        r"\bsequoia\b", r"\bland cruiser\b", r"\bprado\b", r"\bfj cruiser\b",
        r"\bc-hr\b", r"\bvenza\b", r"\bharrier\b", r"\bfortuner\b", r"\brush\b",
        r"\braize\b", r"\bcross\b", r"\bx1\b", r"\bx2\b", r"\bx3\b", r"\bx4\b",
        r"\bx5\b", r"\bx6\b", r"\bx7\b", r"\bix\b", r"\bq2\b", r"\bq3\b",
        r"\bq4\b", r"\bq5\b", r"\bq7\b", r"\bq8\b", r"\bsq5\b", r"\bsq7\b",
        r"\bsq8\b", r"\be-tron\b", r"\bgla\b", r"\bglb\b", r"\bglc\b", r"\bgle\b",
        r"\bgls\b", r"\bglk\b", r"\bgl\b", r"\bml\b", r"\bg-class\b",
        r"\bg\s*class\b", r"\beq[abce]\b", r"\bcayenne\b", r"\bmacan\b",
        r"\bxc40\b", r"\bxc60\b", r"\bxc70\b", r"\bxc90\b", r"\bex30\b", r"\bex90\b",
        r"\bdefender\b", r"\bdiscovery\b", r"\bfreelander\b", r"\bevoque\b",
        r"\bvelar\b", r"\brange rover\b", r"\bf-pace\b", r"\be-pace\b", r"\bi-pace\b",
        r"\bwrangler\b", r"\bcherokee\b", r"\bcompass\b", r"\brenegade\b",
        r"\bcommander\b", r"\bliberty\b", r"\bpatriot\b", r"\bwagoneer\b",
        r"\blaredo\b", r"\bexplorer\b", r"\bescape\b", r"\bedge\b", r"\bexpedition\b",
        r"\bbronco\b", r"\becosport\b", r"\bkuga\b", r"\bpuma\b", r"\bflex\b",
        r"\bexcursion\b", r"\bterritory\b", r"\beverest\b", r"\btahoe\b",
        r"\bsuburban\b", r"\bequinox\b", r"\btraverse\b", r"\bblazer\b",
        r"\btrailblazer\b", r"\btrax\b", r"\bcaptiva\b", r"\btracker\b",
        r"\bacadia\b", r"\bterrain\b", r"\byukon\b", r"\benvoy\b", r"\bjimmy\b",
        r"\bdurango\b", r"\bjourney\b", r"\bnitro\b", r"\bcaliber\b",
        r"\bnavigator\b", r"\baviator\b", r"\bnautilus\b", r"\bcorsair\b",
        r"\bmkc\b", r"\bmkx\b", r"\bmkt\b", r"\bescalade\b", r"\bxt4\b",
        r"\bxt5\b", r"\bxt6\b", r"\bsrx\b", r"\blyriq\b", r"\benclave\b",
        r"\bencore\b", r"\benvision\b", r"\brainier\b", r"\brendezvous\b",
        r"\bmdx\b", r"\brdx\b", r"\bzdx\b", r"\bcdx\b", r"\badx\b", r"\bslx\b",
        r"\brx\b", r"\bnx\b", r"\bux\b", r"\bgx\b", r"\blx\b", r"\btx\b", r"\brz\b",
        r"\bqx\d+\b", r"\bfx\b", r"\bex\b", r"\bjx\b", r"\bqashqai\b", r"\bx-trail\b",
        r"\brogue\b", r"\bmurano\b", r"\bpathfinder\b", r"\bpatrol\b", r"\barmada\b",
        r"\bjuke\b", r"\bkicks\b", r"\bterran\w*\b", r"\bxterra\b", r"\bariya\b",
        r"\bdualis\b", r"\bmagnite\b", r"\btucson\b", r"\bsanta fe\b", r"\bkona\b",
        r"\bpalisade\b", r"\bvenue\b", r"\bcreta\b", r"\bveracruz\b", r"\bix35\b",
        r"\bsportage\b", r"\bsorento\b", r"\btelluride\b", r"\bseltos\b", r"\bniro\b",
        r"\bstonic\b", r"\bsoul\b", r"\bmohave\b", r"\bborrego\b", r"\bcx-\d+\b",
        r"\btribute\b", r"\boutlander\b", r"\bpajero\b", r"\bmontero\b", r"\basx\b",
        r"\brvr\b", r"\beclipse cross\b", r"\bendeavor\b", r"\bforester\b",
        r"\bascent\b", r"\bcrosstrek\b", r"\bxv\b", r"\btribeca\b", r"\bvitara\b",
        r"\bjimny\b", r"\bsx4\b", r"\bs-cross\b", r"\bx-90\b", r"\bxl7\b",
        r"\btiguan\b", r"\btouareg\b", r"\batlas\b", r"\btaos\b", r"\bt-roc\b",
        r"\bt-cross\b", r"\btaigo\b", r"\bid\.?4\b", r"\bid\.?5\b", r"\bid\.?6\b",
        r"\bkodiaq\b", r"\bkaroq\b", r"\bkamiq\b", r"\byeti\b", r"\benyaq\b",
        r"\bformentor\b", r"\bateca\b", r"\barona\b", r"\btarraco\b", r"\btavascan\b",
        r"\bmokka\b", r"\bcrossland\b", r"\bgrandland\b", r"\bantara\b", r"\bfrog\b",
        r"\bfrontera\b", r"\b2008\b", r"\b3008\b", r"\b5008\b", r"\bc3 aircross\b",
        r"\bc4 cactus\b", r"\bc5 aircross\b", r"\bkoleos\b", r"\bkadjar\b",
        r"\bcaptur\b", r"\baustral\b", r"\bduster\b", r"\bjogger\b", r"\bspring\b",
        r"\b500x\b", r"\bfreemont\b", r"\bstelvio\b", r"\btonale\b", r"\bjunior\b",
        r"\bcountryman\b", r"\bpaceman\b", r"\bmodel x\b", r"\bmodel y\b",
        r"\bh1\b", r"\bh2\b", r"\bh3\b", r"\brodeo\b", r"\btrooper\b", r"\bmu-x\b",
        r"\bvehicross\b", r"\baxiom\b", r"\bascender\b", r"\bamigo\b",
        r"\burus\b", r"\bpurosangue\b", r"\bf-pace\b", r"\bdgx\b", r"\bvue\b",
        r"\boutlook\b", r"\btorrent\b", r"\baztek\b", r"\b9-7x\b", r"\b9-4x\b",
        r"\be-pace\b", r"\bxc\b",
    ]),
    ("hatchback", [
        r"\bhatchback\b", r"\bhatch\b", r"\bliftback\b", r"\bgolf\b", r"\bpolo\b",
        r"\blupo\b", r"\bup!\b", r"\bup\b", r"\bfox\b", r"\bscirocco\b", r"\bid\.?3\b",
        r"\bfocus\b", r"\bfiesta\b", r"\bka\b", r"\bcivic hatch\b", r"\bfit\b",
        r"\bjazz\b", r"\bcity\b", r"\bcr-z\b", r"\byaris\b", r"\bauris\b",
        r"\bvitz\b", r"\bpasso\b", r"\bist\b", r"\bstarlet\b", r"\baygo\b",
        r"\baqua\b", r"\bprius c\b", r"\bmatrix\b", r"\bi10\b", r"\bi20\b",
        r"\bi30\b", r"\bix20\b", r"\bgetz\b", r"\batos\b", r"\batoz\b",
        r"\bveloster\b", r"\brio\b", r"\bpicanto\b", r"\bceed\b", r"\bpro_ceed\b",
        r"\bmorning\b", r"\bspark\b", r"\bsonic\b", r"\baveo\b", r"\bbolt\b",
        r"\bmatiz\b", r"\bkalos\b", r"\bswift\b", r"\bignis\b", r"\bbaleno\b",
        r"\balto\b", r"\bcelerio\b", r"\bwagon r\b", r"\bmazda2\b", r"\bmazda3\b",
        r"\bdemio\b", r"\bcolt\b", r"\bmirage\b", r"\bspace star\b", r"\bmicra\b",
        r"\bmarch\b", r"\bnote\b", r"\btiida\b", r"\bpulsar\b", r"\bleaf\b",
        r"\bpixo\b", r"\bmoco\b", r"\bdayz\b", r"\broox\b", r"\bcube\b",
        r"\bclio\b", r"\btwingo\b", r"\bzoe\b", r"\bmegane\b", r"\bmégane\b",
        r"\bsandero\b", r"\b206\b", r"\b207\b", r"\b208\b", r"\b306\b", r"\b307\b",
        r"\b308\b", r"\b106\b", r"\b107\b", r"\b108\b", r"\bcorsa\b", r"\bastra\b",
        r"\badam\b", r"\bkarl\b", r"\bagila\b", r"\bfabia\b", r"\bscala\b",
        r"\bcitigo\b", r"\bfelicia\b", r"\bibiza\b", r"\bleon\b", r"\bleón\b",
        r"\bborn\b", r"\bmii\b", r"\bpanda\b", r"\bpunto\b", r"\b500\b",
        r"\b500e\b", r"\btipo\b", r"\buno\b", r"\bbravo\b", r"\bstilo\b",
        r"\bmito\b", r"\bgiulietta\b", r"\b145\b", r"\b146\b", r"\b147\b",
        r"\bcooper\b", r"\bone\b", r"\bfortwo\b", r"\bforfour\b", r"\ba1\b",
        r"\ba2\b", r"\ba3\b", r"\b1 series\b", r"\bi3\b", r"\ba-class\b",
        r"\bb-class\b", r"\bc30\b", r"\bxb\b", r"\bxd\b", r"\bxa\b", r"\biq\b",
        r"\bversa note\b", r"\bimpreza\b", r"\bjusty\b", r"\bvibe\b", r"\bpt cruiser\b",
        r"\bneon\b", r"\bcaliber\b", r"\bhhr\b", r"\bvolt\b", r"\bcrosstrek\b",
    ]),
]


MOTORCYCLE_CLASSES = {
    # BMW Motorrad (6)
    "BMW/C Series", "BMW/F Series", "BMW/G Series", "BMW/K Series", "BMW/R Series", "BMW/S Series",
    # Suzuki Motorcycles (1)
    "Suzuki/SV Series",
    # Honda Scooters, Mopeds & Underbones (36)
    "Honda/ADV", "Honda/Activa", "Honda/AirBlade", "Honda/Astrea",
    "Honda/CN250 _ Fusion _ Helix _ Spazio", "Honda/Click", "Honda/Cub_Super Cub", "Honda/Dio",
    "Honda/Dream", "Honda/Dylan", "Honda/Foresight", "Honda/Forza",
    "Honda/Future", "Honda/Giorno", "Honda/Gyro", "Honda/Innova",
    "Honda/Joker _ SRX", "Honda/Lead", "Honda/PCX Series", "Honda/PS Series",
    "Honda/Pantheon", "Honda/SH Series", "Honda/SJ Series", "Honda/Scoopy",
    "Honda/Silver Wing", "Honda/Spacy", "Honda/Supra", "Honda/Tact",
    "Honda/Today (AF Series)", "Honda/Vario", "Honda/Vision", "Honda/Wave",
    "Honda/Win", "Honda/Winner", "Honda/X-ADV", "Honda/Zoomer",
    # Honda Motorcycles (33)
    "Honda/Bros", "Honda/CB Series", "Honda/CBF Series", "Honda/CBR Series",
    "Honda/CBX Series", "Honda/CG Series", "Honda/CL Series", "Honda/CM Series",
    "Honda/CMX Series (Rebel)", "Honda/CRF Series", "Honda/CTX Series", "Honda/CX Series",
    "Honda/DN-01", "Honda/Gold Wing", "Honda/MSX", "Honda/Monkey",
    "Honda/NC Series", "Honda/NSR Series", "Honda/NT Series", "Honda/NTV 650",
    "Honda/NV Series", "Honda/NX Series", "Honda/Pacific Coast", "Honda/ST Series",
    "Honda/Steed", "Honda/VF Series", "Honda/VFR Series", "Honda/VRX400 Roadster",
    "Honda/VT Series", "Honda/VTR Series", "Honda/VTX Series", "Honda/Valkyrie",
    "Honda/XR_XL Series", "Honda/Blade",
}


EXACT_BODY_TYPE_OVERRIDES = {
    # Fix cross-make keyword collisions
    "Ford/Mustang Mach-E": "suv",
    "Suzuki/Jimny Sierra": "suv",
    "Toyota/Hilux Surf": "suv",
    "Volkswagen/Atlas": "suv",
    "Nissan/Safari": "suv",
    "Honda/M-NV": "suv",
    "Ford/Sierra": "sedan",
    "Buick/Master Six": "sedan",
    "Chrysler/Neon": "sedan",
    "Toyota/Sprinter": "sedan",
    "Toyota/Sprinter Marino": "sedan",
    "Toyota/Sprinter Trueno": "coupe",
    "Toyota/Sprinter Carib": "wagon",
    "Mazda/RX-7": "coupe",
    "Mazda/RX-8": "coupe",
    "Nissan/Liberty": "van",
    "Volkswagen/California": "van",
    "Volkswagen/Grand California": "van",
    "Nissan/Sunny California": "wagon",
    # SUVs previously falling into sedan/other
    "Audi/Q6_SQ6": "suv",
    "Buick/Envista": "suv",
    "Cupra/Terramar": "suv",
    "Ford/Equator": "suv",
    "Ford/Police Interceptor Utility": "suv",
    "GMC/Hummer EV": "suv",
    "GMC/Typhoon": "suv",
    "Honda/Breeze": "suv",
    "Honda/Crossroad": "suv",
    "Honda/Prologue": "suv",
    "Honda/UR-V": "suv",
    "Honda/Vezel": "suv",
    "Honda/XR-V": "suv",
    "Honda/e_NP1": "suv",
    "Honda/e_NP2": "suv",
    "Honda/e_NS1": "suv",
    "Honda/e_Ny1": "suv",
    "Hyundai/Bayon": "suv",
    "Hyundai/Galloper": "suv",
    "Lexus/LBX": "suv",
    "Mazda/EZ-60": "suv",
    "Mazda/MX-30": "suv",
    "Nissan/Kix": "suv",
    "Nissan/Mistral": "suv",
    "Nissan/Rasheen": "suv",
    "Nissan/Terra": "suv",
    "Subaru/Solterra": "suv",
    "Toyota/Cami": "suv",
    "Toyota/Kluger": "suv",
    "Toyota/Urban Cruiser": "suv",
    "Toyota/bZ4X": "suv",
    "Volkswagen/ID.Unyx 06": "suv",
    "Volkswagen/Iltis": "suv",
    "Volkswagen/Nivus": "suv",
    "Volkswagen/Tacqua": "suv",
    "Volkswagen/Talagon": "suv",
    "Volkswagen/Tavendor": "suv",
    "Volkswagen/Tayron": "suv",
    "Volkswagen/Teramont": "suv",
    "Volkswagen/Tharu": "suv",
    # Vans / MPVs previously falling into sedan
    "Chrysler/Voyager": "van",
    "Ford/Aerostar": "van",
    "Ford/Econovan": "van",
    "Ford/Freda": "van",
    "Ford/Freestar": "van",
    "Ford/Spectron": "van",
    "Ford/Windstar": "van",
    "GMC/Vandura": "van",
    "Honda/Mobilio": "van",
    "Honda/N BOX": "van",
    "Honda/S-MX": "van",
    "Honda/Street": "van",
    "Honda/Vamos": "van",
    "Hyundai/Entourage": "van",
    "Hyundai/Grace": "van",
    "Hyundai/Grand Starex": "van",
    "Hyundai/H-1": "van",
    "Lexus/LM": "van",
    "Mazda/5": "van",
    "Mazda/Biante": "van",
    "Mazda/Bongo": "van",
    "Mazda/Bongo Friendee": "van",
    "Mitsubishi/Space Runner": "van",
    "Nissan/Cherry Vanette": "van",
    "Nissan/Clipper": "van",
    "Nissan/Datsun Vanette": "van",
    "Nissan/Evalia": "van",
    "Nissan/Homy": "van",
    "Nissan/Interstar": "van",
    "Nissan/Kubistar": "van",
    "Nissan/Lafesta": "van",
    "Nissan/Largo": "van",
    "Nissan/Prairie": "van",
    "Nissan/Presage": "van",
    "Nissan/Primastar": "van",
    "Nissan/S-Cargo": "van",
    "Nissan/Sunny Vanette": "van",
    "Nissan/Townstar": "van",
    "Nissan/Urvan": "van",
    "Nissan/Vanette": "van",
    "Nissan/Vanette Largo": "van",
    "Suzuki/Ertiga": "van",
    "Suzuki/Every": "van",
    "Toyota/Avanza": "van",
    "Toyota/Avensis Verso": "van",
    "Toyota/Commuter": "van",
    "Toyota/Corolla Verso": "van",
    "Toyota/Gaia": "van",
    "Toyota/Granvia": "van",
    "Toyota/Innova": "van",
    "Toyota/Ipsum": "van",
    "Toyota/Isis": "van",
    "Toyota/LiteAce": "van",
    "Toyota/Nadia": "van",
    "Toyota/Picnic": "van",
    "Toyota/Roomy": "van",
    "Toyota/Sienta": "van",
    "Toyota/Tank": "van",
    "Toyota/TownAce": "van",
    "Toyota/Veloz": "van",
    "Toyota/Verso": "van",
    "Toyota/Wish": "van",
    "Volkswagen/Crafter": "van",
    "Volkswagen/CrossCaddy": "van",
    "Volkswagen/ID.Buzz": "van",
    "Volkswagen/LT": "van",
    "Volkswagen/Suran": "van",
    "Volkswagen/Vanagon": "van",
    "Volkswagen/Viloran": "van",
    # Pickups previously falling into sedan
    "Dodge/D-Series": "pickup",
    "Ford/Courier": "pickup",
    "Ford/F-1": "pickup",
    "Ford/F-100": "pickup",
    "Ford/Otosan P100": "pickup",
    "Ford/Ranchero": "pickup",
    "Mazda/B-Series": "pickup",
    "Mazda/BT-50": "pickup",
    "Volkswagen/Taro": "pickup",
    # Coupes / Convertibles previously falling into sedan
    "Acura/CL": "coupe",
    "BMW/E9": "coupe",
    "BMW/M1": "coupe",
    "BMW/i8": "coupe",
    "Cadillac/Allante": "convertible",
    "Cadillac/ELR": "coupe",
    "Cadillac/XLR": "convertible",
    "Ford/Capri": "coupe",
    "Ford/GT40": "coupe",
    "Ford/Probe": "coupe",
    "Honda/S660": "convertible",
    "Honda/S800": "coupe",
    "Mazda/MX-3": "coupe",
    "Mazda/MX-6": "coupe",
    "Nissan/100NX": "coupe",
    "Nissan/Z": "coupe",
    "Subaru/Alcyone": "coupe",
    "Subaru/SVX": "coupe",
    "Subaru/XT": "coupe",
    "Toyota/Cynos": "coupe",
    "Toyota/Soarer": "coupe",
    "Volkswagen/Corrado": "coupe",
    "Volkswagen/Karmann-Ghia": "coupe",
    # Hatchbacks / Wagons previously falling into sedan
    "BMW/2 Series": "coupe",
    "Honda/Brio": "hatchback",
    "Honda/e": "hatchback",
    "Mazda/2": "hatchback",
    "Mazda/3": "hatchback",
    "Mazda/Verisa": "hatchback",
    "Toyota/Allex": "hatchback",
    "Toyota/FunCargo": "hatchback",
    "Toyota/Porte": "hatchback",
    "Toyota/Ractis": "hatchback",
    "Toyota/bB": "hatchback",
    "Volkswagen/Brasília": "hatchback",
    "Volkswagen/CrossGolf": "hatchback",
    "Volkswagen/Gol": "hatchback",
    "Volkswagen/Rabbit": "hatchback",
    # Tier 2 Qwen3-VL visual audit verified fixes
    "Honda/Integra SJ": "sedan",
    "Alfa Romeo/Junior Zagato": "coupe",
    "Alfa Romeo/Crosswagon Q4": "wagon",
    "Chrysler/Prowler": "convertible",
    "Alfa Romeo/2600": "convertible",
    "Alfa Romeo/6C": "convertible",
    "BMW/327": "convertible",
    "BMW/328": "convertible",
    "Ford/Model T": "convertible",
    "Volkswagen/Buggy": "convertible",
    "Alfa Romeo/1750": "coupe",
    "Alfa Romeo/1900": "coupe",
    "Alfa Romeo/2000": "coupe",
    "Alfa Romeo/Sprint": "coupe",
    "Alfa Romeo/TZ": "coupe",
    "Audi/Quattro": "coupe",
    "BMW/320_321": "coupe",
    "BMW/Isetta": "coupe",
    "Buick/GS": "coupe",
    "Buick/Riviera": "coupe",
    "Chevrolet/Monte Carlo": "coupe",
    "Chrysler/Cordoba": "coupe",
    "Chrysler/Daytona": "coupe",
    "Dodge/Daytona": "coupe",
    "Ford/Cougar": "coupe",
    "Ford/Gran Torino": "coupe",
    "Ford/OSI": "coupe",
    "Ford/RS200": "coupe",
    "Ford/Torino": "coupe",
    "Toyota/Corolla Levin": "coupe",
    "Volkswagen/XL1": "coupe",
    "Chrysler/Ypsilon": "hatchback",
    "Ford/Festiva": "hatchback",
    "Honda/Logo": "hatchback",
    "Honda/Today": "hatchback",
    "Infiniti/Q30": "hatchback",
    "Kia/Ray": "hatchback",
    "Kia/Venga": "hatchback",
    "Kia/Visto": "hatchback",
    "Mazda/Axela": "hatchback",
    "Mazda/Carol": "hatchback",
    "Subaru/R1": "hatchback",
    "Subaru/R2": "hatchback",
    "Subaru/Rex": "hatchback",
    "Subaru/Trezia": "hatchback",
    "Subaru/Vivio": "hatchback",
    "Toyota/Duet": "hatchback",
    "Toyota/Will Cypha": "hatchback",
    "Toyota/Will VS": "hatchback",
    "Chevrolet/AK-Series": "pickup",
    "Chevrolet/Advance-Design": "pickup",
    "Chevrolet/Apache": "pickup",
    "Dodge/B-Series": "pickup",
    "Ford/Cargo": "pickup",
    "Ford/F-550": "pickup",
    "Ford/F-600": "pickup",
    "Ford/F-650": "pickup",
    "Ford/F-750": "pickup",
    "Ford/F-800": "pickup",
    "Ford/F-Max": "pickup",
    "Ford/L-Series": "pickup",
    "GMC/Blue Chip Series": "pickup",
    "GMC/CCKW": "pickup",
    "GMC/C_K-Series": "pickup",
    "GMC/New Design": "pickup",
    "GMC/Top Kick": "pickup",
    "Isuzu/810": "pickup",
    "Isuzu/C_E-Series": "pickup",
    "Isuzu/F-Series": "pickup",
    "Isuzu/Forward": "pickup",
    "Isuzu/Giga": "pickup",
    "Isuzu/KB": "pickup",
    "Isuzu/N-Series": "pickup",
    "Jeep/Comanche": "pickup",
    "Jeep/J-Series": "pickup",
    "Kia/Bongo": "pickup",
    "Kia/Ceres": "pickup",
    "Kia/Granto": "pickup",
    "Kia/K-Series Trucks": "pickup",
    "Kia/Rhino": "pickup",
    "Mazda/Proceed": "pickup",
    "Mitsubishi/Canter": "pickup",
    "Nissan/Atleon": "pickup",
    "Nissan/Datsun": "pickup",
    "Nissan/Diesel Big Thumb": "pickup",
    "Nissan/Diesel C-Series": "pickup",
    "Nissan/Diesel Condor": "pickup",
    "Nissan/Eco": "pickup",
    "Nissan/NT300_400": "pickup",
    "Nissan/Skystar": "pickup",
    "Nissan/Trade": "pickup",
    "Volkswagen/Constellation": "pickup",
    "Volkswagen/Delivery": "pickup",
    "Volkswagen/L80": "pickup",
    "Volvo/FH": "pickup",
    "Chevrolet/2123 Niva": "suv",
    "Chrysler/Aspen": "suv",
    "Dodge/Hornet": "suv",
    "Ford/Freestyle": "suv",
    "Ford/GP _ GPW": "suv",
    "Ford/M151 MUTT": "suv",
    "Ford/Taurus X": "suv",
    "Honda/Z": "suv",
    "Isuzu/Bighorn": "suv",
    "Jeep/Avenger": "suv",
    "Jeep/CJ-Series": "suv",
    "Kia/EV3": "suv",
    "Kia/EV5": "suv",
    "Kia/EV6": "suv",
    "Kia/EV9": "suv",
    "Kia/KX1": "suv",
    "Kia/KX3": "suv",
    "Kia/Retona": "suv",
    "Kia/Sonet": "suv",
    "Mazda/Proceed Levante": "suv",
    "Mazda/Proceed Marvie": "suv",
    "Toyota/Veloz": "suv",
    "Ford/E-Series": "van",
    "Ford/F-59": "van",
    "Ford/Fiesta Courier": "van",
    "Honda/Capa": "van",
    "Honda/Edix": "van",
    "Honda/FR-V": "van",
    "Honda/N-WGN": "van",
    "Honda/That's": "van",
    "Isuzu/Citibus": "van",
    "Isuzu/Citiport": "van",
    "Isuzu/Midi": "van",
    "Kia/AM818 Cosmos": "van",
    "Kia/Besta": "van",
    "Kia/Combi": "van",
    "Kia/Granbird": "van",
    "Kia/Joice": "van",
    "Kia/New Cosmos": "van",
    "Kia/PV5": "van",
    "Kia/Pregio": "van",
    "Mazda/8": "van",
    "Mazda/E-Series": "van",
    "Mazda/Scrum": "van",
    "Nissan/Bassara": "van",
    "Nissan/Livina": "van",
    "Nissan/Otti": "van",
    "Subaru/Domingo": "van",
    "Subaru/E10_E12": "van",
    "Subaru/Libero": "van",
    "Subaru/Stella": "van",
    "Subaru/Traviq": "van",
    "Toyota/Corolla Spacio": "van",
    "Toyota/Opa": "van",
    "Toyota/ProAce": "van",
    "Toyota/ProAce City": "van",
    "Toyota/Raum": "van",
    "Toyota/Succeed": "van",
    "Audi/RS2": "wagon",
    "Audi/RS6": "wagon",
    "Ford/Country Sedan": "wagon",
    "Ford/Country Squire": "wagon",
    "Honda/Orthia": "wagon",
    "Mitsubishi/Legnum": "wagon",
    "Subaru/Exiga": "wagon",
    "Suzuki/Swace": "wagon",
    "Volkswagen/Parati": "wagon",
    "Volkswagen/R36": "wagon",
}


def infer_body_type(class_name: str) -> str:
    """Infer one of the 9 canonical body types for a `Make/Model` label."""
    if class_name in MOTORCYCLE_CLASSES:
        return "motorcycle"
    if class_name in EXACT_BODY_TYPE_OVERRIDES:
        return EXACT_BODY_TYPE_OVERRIDES[class_name]
    if "/" in class_name:
        make, model = class_name.split("/", 1)
    else:
        make, model = "", class_name

    # First check explicit string normalization on the model name
    norm = normalize_body_type(model)
    if norm is not None and len(model.split()) > 1:
        # Only trust direct normalize_body_type when a body-style keyword is explicit
        for kw in ("sedan", "saloon", "suv", "hatchback", "hatch", "coupe", "coupé",
                   "convertible", "cabriolet", "roadster", "wagon", "estate", "pickup", "van", "minivan"):
            if re.search(rf"\b{re.escape(kw)}\b", model.lower()):
                return norm

    text = f"{make} {model}".lower().replace("_", " ")
    for body_type, patterns in _MODEL_KEYWORD_RULES:
        for pat in patterns:
            if re.search(pat, text):
                return body_type

    # Default fallback for standard passenger cars not matched above
    return "sedan"


def main():
    parser = argparse.ArgumentParser(description="Build 8-class body type map & projection matrix.")
    parser.add_argument("--label-map", default=str(DEFAULT_LABEL_MAP))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    label_map_path = Path(args.label_map)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(label_map_path, "r", encoding="utf-8") as f:
        lm = json.load(f)

    class_to_idx = lm.get("class_to_idx", lm.get("model_to_idx"))
    num_classes = len(class_to_idx)
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}

    class_to_body = {}
    proj = np.zeros((num_classes, NUM_BODY_TYPES), dtype=np.float32)
    counts = Counter()

    for idx in range(num_classes):
        cls_name = idx_to_class[idx]
        bt = infer_body_type(cls_name)
        bt_idx = BODY_TYPE_TO_IDX[bt]
        class_to_body[cls_name] = bt
        proj[idx, bt_idx] = 1.0
        counts[bt] += 1

    map_path = out_dir / f"body_type_map_{num_classes}.json"
    proj_path = out_dir / f"body_type_proj_{num_classes}.npy"

    payload = {
        "num_classes": num_classes,
        "num_body_types": NUM_BODY_TYPES,
        "body_types": BODY_TYPES,
        "body_type_to_idx": BODY_TYPE_TO_IDX,
        "class_to_body_type": class_to_body,
    }
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    np.save(proj_path, proj)

    print(f"[BodyType] Wrote {map_path} ({num_classes} classes)")
    print(f"[BodyType] Wrote {proj_path} (shape {proj.shape})")
    for bt in BODY_TYPES:
        print(f"  {bt:12s}: {counts[bt]}")


if __name__ == "__main__":
    main()
