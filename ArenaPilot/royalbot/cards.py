"""Russian card labels and Buttercup by B) vocabulary keys.

The hand uses card names. Entities on the field are separate model tokens:
e.g. the Goblin Cage and the brawler that emerges from it share one card.
The base names below are independent of hero/evolution flags. Keep the table
independent of ONNX sessions so the UI can initialise before loading weights.
"""

_UNKNOWN = "unknown"

# slug: (display name, card token, representative unit token).
# None means no such token. An area effect is not itself a battlefield unit.
_CARDS = {
    "archer-queen": ("Королева лучниц", "ArcherQueen", "ArcherQueen"),
    "archers": ("Лучницы", "Archer", "Archer"),
    "arrows": ("Стрелы", "Arrows", None),
    "baby-dragon": ("Дракончик", "BabyDragon", "BabyDragon"),
    "balloon": ("Шар", "Balloon", "Balloon"),
    "bandit": ("Бандитка", "Assassin", "Assassin"),
    "barbarian-barrel": ("Варварская бочка", "BarbLog", "Barbarian"),
    "barbarian-hut": ("Хижина варваров", "BarbarianHut", "BarbarianHut"),
    "barbarian-king": ("Король варваров", None, None),
    "barbarians": ("Варвары", "Barbarians", "Barbarian"),
    "bats": ("Летучие мыши", "Bats", "Bat"),
    "battle-healer": ("Целительница-воин", "BattleHealer", "BattleHealer"),
    "battle-ram": ("Боевой таран", "BattleRam", "BattleRam"),
    "berserker": ("Берсеркша", "Berserker", "Berserker"),
    "bomb-tower": ("Башня-бомбёжка", "BombTower", "BombTower"),
    "bomber": ("Подрывник", "Bomber", "Bomber"),
    "boss-bandit": ("Главная бандитка", "BossBandit", "BossBandit"),
    "bowler": ("Вышибала", "Bowler", "Bowler"),
    "cannon": ("Пушка", "Cannon", "Cannon"),
    "cannon-cart": ("Повозка с пушкой", "MovingCannon", "MovingCannon"),
    "clone": ("Клон", "Clone", None),
    "dark-prince": ("Тёмный принц", "DarkPrince", "DarkPrince"),
    "dart-goblin": ("Гоблин с дротиками", "BlowdartGoblin", "BlowdartGoblin"),
    "earthquake": ("Землетрясение", "Earthquake", None),
    "electro-dragon": ("Электродракон", "ElectroDragon", "ElectroDragon"),
    "electro-giant": ("Электрогигант", "ElectroGiant", "ElectroGiant"),
    "electro-spirit": ("Электрический дух", "ElectroSpirit", "ElectroSpirit"),
    "electro-wizard": ("Громовержец", "ElectroWizard", "ElectroWizard"),
    "elite-barbarians": ("Элитные варвары", "AngryBarbarians", "AngryBarbarian"),
    "elixir-collector": ("Сборщик эликсира", "Elixir Collector", "ElixirCollector"),
    "elixir-golem": ("Эликсирный голем", "ElixirGolem", "ElixirGolem1"),
    "executioner": ("Палач", "AxeMan", "AxeMan"),
    "fire-spirit": ("Огненный дух", "FireSpirits", "FireSpirits"),
    "fireball": ("Огненный шар", "Fireball", None),
    "firecracker": ("Огненная лучница", "Firecracker", "Firecracker"),
    "fisherman": ("Рыбак", "Fisherman", "Fisherman"),
    "flying-machine": ("Летучка", "DartBarrell", "DartBarrell"),
    "freeze": ("Заморозка", "Freeze", None),
    "furnace": ("Печь", "FirespiritHut", "Furnace_rework"),
    "giant": ("Гигант", "Giant", "Giant"),
    "giant-skeleton": ("Гигантский скелет", "GiantSkeleton", "GiantSkeleton"),
    "giant-snowball": ("Гигантский снежок", "Snowball", None),
    "goblin-barrel": ("Гоблинская бочка", "GoblinBarrel", "BarrelGoblin"),
    "goblin-cage": ("Клетка с гоблином", "GoblinCage", "GoblinCage"),
    "goblin-curse": ("Проклятие гоблинов", "GoblinCurse", "GoblinCurseGoblin"),
    "goblin-demolisher": ("Гоблин-подрывник", "GoblinDemolisher", "GoblinDemolisher"),
    "goblin-drill": ("Гоблинский бур", "GoblinDrill", "GoblinDrill"),
    "goblin-gang": ("Банда гоблинов", "GoblinGang", "Goblin_Stab"),
    "goblin-giant": ("Гоблин-гигант", "GoblinGiant", "GoblinGiant"),
    "goblin-hut": ("Хижина гоблинов", "GoblinHut", "GoblinHut_Rework"),
    "goblin-machine": ("Гоблинская машина", "GoblinMachine", "GoblinMachine"),
    "goblins": ("Гоблины", "Goblins", "Goblin"),
    "goblinstein": ("Гоблинштейн", "Goblinstein", "goblinstein"),
    "golden-knight": ("Золотой рыцарь", "GoldenKnight", "GoldenKnight"),
    "golem": ("Голем", "Golem", "Golem"),
    "graveyard": ("Кладбище", "Graveyard", "Graveyard_rework_Skeleton"),
    "guards": ("Стражи", "SkeletonWarriors", "SkeletonWarrior"),
    "heal-spirit": ("Дух исцеления", "Heal", "HealSpirit"),
    "hog-rider": ("Всадник на кабане", "HogRider", "HogRider"),
    "hunter": ("Охотник", "Hunter", "Hunter"),
    "ice-golem": ("Ледяной голем", "IceGolemite", "IceGolemite"),
    "ice-spirit": ("Ледяной дух", "IceSpirits", "IceSpirits"),
    "ice-wizard": ("Ледяной колдун", "IceWizard", "IceWizard"),
    "inferno-dragon": ("Пламенный дракон", "InfernoDragon", "InfernoDragon"),
    "inferno-tower": ("Адская башня", "InfernoTower", "InfernoTower"),
    "knight": ("Рыцарь", "Knight", "Knight"),
    "lava-hound": ("Адская гончая", "LavaHound", "LavaHound"),
    "lightning": ("Молния", "Lightning", None),
    "little-prince": ("Маленький принц", "LittlePrince", "LittlePrince"),
    "lumberjack": ("Дровосек", "RageBarbarian", "RageBarbarian"),
    "magic-archer": ("Магический лучник", "EliteArcher", "EliteArcher"),
    "mega-knight": ("Мегарыцарь", "MegaKnight", "MegaKnight"),
    "mega-minion": ("Мегаминьон", "MegaMinion", "MegaMinion"),
    "mighty-miner": ("Шустрый шахтёр", "MightyMiner", "MightyMiner"),
    "miner": ("Шахтёр", "Miner", "Miner"),
    "mini-pekka": ("Мини-П.Е.К.К.А.", "MiniPekka", "MiniPekka"),
    "minion-giant": ("Миньон-гигант", "MinionGiant", "MinionGiant"),
    "minion-horde": ("Орда миньонов", "MinionHorde", "Minion"),
    "minions": ("Миньоны", "Minions", "Minion"),
    "mirror": ("Зеркало", "Mirror", None),
    "monk": ("Монах", "Monk", "Monk"),
    "mortar": ("Мортира", "Mortar", "Mortar"),
    "mother-witch": ("Ведьмина бабушка", "WitchMother", "WitchMother"),
    "musketeer": ("Мушкетёр", "Musketeer", "Musketeer"),
    "night-witch": ("Ночная ведьма", "DarkWitch", "DarkWitch"),
    "pekka": ("П.Е.К.К.А.", "Pekka", "Pekka"),
    "phoenix": ("Феникс", "Phoenix", "Phoenix"),
    "poison": ("Яд", "Poison", None),
    "prince": ("Принц", "Prince", "Prince"),
    "princess": ("Принцесса", "Princess", "Princess"),
    "rage": ("Ярость", "Rage", None),
    "ram-rider": ("Всадница на баране", "RamRider", "Ram"),
    "rascals": ("Разбойники", "Rascals", "RascalBoy"),
    "rocket": ("Ракета", "Rocket", None),
    "ronin": ("Ронин", "Ronin", "Ronin"),
    "royal-delivery": ("Королевская почта", "RoyalDelivery", "DeliveryRecruit"),
    "royal-ghost": ("Королевский призрак", "Ghost", "Ghost"),
    "royal-giant": ("Королевский гигант", "RoyalGiant", "RoyalGiant"),
    "royal-hogs": ("Королевские кабаны", "RoyalHogs", "RoyalHog"),
    "royal-recruits": ("Королевские рекруты", "RoyalRecruits", "Recruit"),
    "rune-giant": ("Руническая гигантша", "GiantBuffer", "GiantBuffer"),
    "skeleton-army": ("Армия скелетов", "SkeletonArmy", "Skeleton"),
    "skeleton-barrel": ("Бочка со скелетами", "SkeletonBalloon", "SkeletonBalloon"),
    "skeleton-dragons": ("Костяные драконы", "SkeletonDragons", "SkeletonDragon"),
    "skeleton-king": ("Король скелетов", "SkeletonKing", "SkeletonKing"),
    "skeletons": ("Скелеты", "Skeletons", "Skeleton"),
    "sparky": ("Спарки", "ZapMachine", "ZapMachine"),
    "spear-goblins": ("Гоблины-копейщики", "SpearGoblins", "SpearGoblin"),
    "spirit-empress": ("Императрица духов", "MergeMaiden", "MergeMaiden_Normal"),
    "suspicious-bush": ("Подозрительный куст", "SuspiciousBush", "SuspiciousBush"),
    "tesla": ("Тесла", "Tesla", "Tesla"),
    "the-log": ("Бревно", "Log", None),
    "three-musketeers": ("Три мушкетёра", "ThreeMusketeers", "ThreeMusketeer_Rework_Character_1"),
    "tombstone": ("Надгробие", "Tombstone", "Tombstone"),
    "tornado": ("Торнадо", "Tornado", None),
    "valkyrie": ("Валькирия", "Valkyrie", "Valkyrie"),
    "vines": ("Лоза", "Vines", None),
    "void": ("Бездна", "DarkMagic", None),
    "wall-breakers": ("Стенобои", "Wallbreakers", "Wallbreaker"),
    "witch": ("Ведьма", "Witch", "Witch"),
    "wizard": ("Колдун", "Wizard", "Wizard"),
    "x-bow": ("Арбалет", "Xbow", "Xbow"),
    "zap": ("Разряд", "Zap", None),
    "zappies": ("Мини-генераторы", "MiniSparkys", "MiniZapMachine"),
}

# Recognisable variants and secondary units must not inherit their parent's
# stats. In particular these are not additional enemy deployments.
_VARIANTS = {
    "brawler": "GoblinBrawler",
    "elixir-golem-medium": "ElixirGolem2",
    "elixir-golem-small": "ElixirGolem4",
    "goblinstein-doctor": "goblinstein_doctor",
    "golemite": "Golemite",
    "hog": "VoodooHog",
    "lava-pup": "LavaPups",
    "phoenix-egg": "PhoenixEgg",
    "phoenix-small": "PhoenixNoRespawn",
    "rascal-girl": "RascalGirl",
    "royal-guardian": "ChampionGuard",
    "spirit-empress-mounted": "MergeMaiden_Mounted",
}


def ru(slug: str) -> str:
    """Localised card name for the UI, including cards newer than the model."""
    row = _CARDS.get(slug)
    return row[0] if row else _UNKNOWN


def card_name(slug: str) -> str:
    """Base card token without the 'card:' namespace."""
    row = _CARDS.get(slug)
    return row[1] if row and row[1] else _UNKNOWN


def unit_name(slug: str, unit: str = "") -> str:
    """Entity token without 'unit:'. The optional unit comes from BoardDetector."""
    row = _CARDS.get(slug)
    if not row or not row[2]:
        return _UNKNOWN
    if not unit or unit == slug:
        return row[2]
    # Resolve each raw detector label through the same map as BoardDetector.
    # Never substitute a different card's secondary unit on conflicting input.
    from .board import _CARDS as detected_cards

    if detected_cards.get(unit) != slug:
        return _UNKNOWN
    return _VARIANTS.get(unit, row[2])
