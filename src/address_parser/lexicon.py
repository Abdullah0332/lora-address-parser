"""Word lists for the synthetic generator, one `Locale` per country. Postal codes are random."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StreetType:
    full: str  # carries its own spacing: "straße", " Street", "Rue "
    abbr: str | None = None
    prefix: bool = False

    def compose(self, base: str, abbreviated: bool = False) -> str:
        part = self.abbr if abbreviated and self.abbr else self.full
        return part + base if self.prefix else base + part


@dataclass(frozen=True)
class StreetFamily:
    """Bases and the street types they can be combined with."""

    bases: tuple[str, ...]
    types: tuple[StreetType, ...]


@dataclass(frozen=True)
class Locale:
    code: str
    weight: float
    families: tuple[StreetFamily, ...]
    cities: tuple[tuple[str, str | None], ...]
    country_names: tuple[str, ...]
    postal_style: str
    number_first: bool
    language: str
    unit_labels: tuple[str, ...] = ()
    unit_before_street: bool = False
    postal_prefix: str | None = None
    transliteration: str | None = None


_GERMAN_JOINED = StreetFamily(
    bases=(
        "Haupt", "Bahnhof", "Schiller", "Goethe", "Linden", "Garten", "Berg", "Kirch",
        "Schul", "Wald", "Mozart", "Beethoven", "Rosen", "Birken", "Mühlen", "Feld",
        "Wiesen", "Dorf", "Park", "Buchen", "Eichen", "Tannen", "Ahorn", "Brunnen",
        "Friedhof", "Schloss", "Markt", "Post", "Jäger", "Kastanien", "Blumen", "Ufer",
    ),
    types=(
        StreetType("straße", "str."),
        StreetType("weg"),
        StreetType("platz", "pl."),
        StreetType("allee"),
        StreetType("gasse"),
        StreetType("ring"),
    ),
)

_GERMAN_SEPARATE = StreetFamily(
    bases=(
        "Berliner", "Münchner", "Hamburger", "Kölner", "Frankfurter", "Leipziger",
        "Dresdner", "Stuttgarter", "Bremer", "Kieler", "Lübecker", "Potsdamer",
        "Mainzer", "Kasseler", "Rostocker", "Erfurter",
    ),
    types=(
        StreetType(" Straße", " Str."),
        StreetType(" Allee"),
        StreetType(" Platz", " Pl."),
        StreetType(" Chaussee"),
    ),
)

_GERMAN_FIXED = StreetFamily(
    bases=(
        "Am Markt", "Unter den Linden", "An der Kirche", "Im Winkel", "Zum Sportplatz",
        "Auf der Heide", "Am Bahndamm", "Hinter den Gärten", "Zur Mühle", "Am Stadtpark",
        "An der Aue", "Im Grund",
    ),
    types=(StreetType(""),),
)

_GERMAN_FAMILIES = (_GERMAN_JOINED, _GERMAN_SEPARATE, _GERMAN_FIXED)

_ENGLISH_TYPES_US = (
    StreetType(" Street", " St"),
    StreetType(" Avenue", " Ave"),
    StreetType(" Boulevard", " Blvd"),
    StreetType(" Road", " Rd"),
    StreetType(" Drive", " Dr"),
    StreetType(" Lane", " Ln"),
    StreetType(" Court", " Ct"),
)

_ENGLISH_TYPES_GB = (
    StreetType(" Street", " St"),
    StreetType(" Road", " Rd"),
    StreetType(" Lane", " Ln"),
    StreetType(" Avenue", " Ave"),
    StreetType(" Close", " Cl"),
    StreetType(" Gardens", " Gdns"),
    StreetType(" Crescent", " Cres"),
    StreetType(" Way"),
)

LOCALES: tuple[Locale, ...] = (
    Locale(
        code="DE",
        language="de",
        weight=0.34,
        families=_GERMAN_FAMILIES,
        cities=tuple((c, None) for c in (
            "Berlin", "Hamburg", "München", "Köln", "Frankfurt am Main", "Stuttgart",
            "Düsseldorf", "Leipzig", "Dortmund", "Essen", "Bremen", "Dresden", "Hannover",
            "Nürnberg", "Duisburg", "Bochum", "Wuppertal", "Bielefeld", "Bonn", "Münster",
            "Karlsruhe", "Mannheim", "Augsburg", "Wiesbaden", "Mönchengladbach",
            "Gelsenkirchen", "Braunschweig", "Kiel", "Chemnitz", "Aachen", "Magdeburg",
            "Freiburg im Breisgau", "Krefeld", "Lübeck", "Oberhausen", "Erfurt", "Mainz",
            "Rostock", "Kassel", "Bad Homburg", "Sankt Augustin",
            "Neustadt an der Weinstraße", "Rothenburg ob der Tauber", "Saarbrücken",
        )),
        country_names=("Germany", "Deutschland", "DE"),
        postal_style="digits5",
        number_first=False,
        unit_labels=("Whg.", "Wohnung", "App.", "Apartment"),
        postal_prefix="D-",
        transliteration="german",
    ),
    Locale(
        code="AT",
        language="de",
        weight=0.08,
        families=_GERMAN_FAMILIES,
        cities=tuple((c, None) for c in (
            "Wien", "Graz", "Linz", "Salzburg", "Innsbruck", "Klagenfurt", "Villach",
            "Wels", "Sankt Pölten", "Dornbirn", "Steyr", "Feldkirch", "Bregenz", "Leoben",
            "Krems an der Donau", "Baden bei Wien",
        )),
        country_names=("Austria", "Österreich", "AT"),
        postal_style="digits4",
        number_first=False,
        unit_labels=("Top", "Tür"),
        postal_prefix="A-",
        transliteration="german",
    ),
    Locale(
        code="CH",
        language="de",
        weight=0.08,
        families=_GERMAN_FAMILIES,
        cities=tuple((c, None) for c in (
            "Zürich", "Basel", "Bern", "Luzern", "St. Gallen", "Winterthur", "Biel",
            "Thun", "Köniz", "Schaffhausen", "Chur", "Uster", "Zug", "Aarau",
            "Frauenfeld", "Rapperswil-Jona",
        )),
        country_names=("Switzerland", "Schweiz", "CH"),
        postal_style="digits4",
        number_first=False,
        unit_labels=("Whg.", "Wohnung"),
        postal_prefix="CH-",
        transliteration="german",
    ),
    Locale(
        code="NL",
        language="nl",
        weight=0.10,
        families=(
            StreetFamily(
                bases=(
                    "Prins", "Keizer", "Heren", "Dorps", "Kerk", "School", "Molen",
                    "Station", "Wilhelmina", "Juliana", "Beatrix", "Oranje", "Linden",
                    "Eiken", "Beuken", "Kastanje", "Tulpen", "Rozen", "Haven", "Nieuw",
                ),
                types=(
                    StreetType("straat", "str."),
                    StreetType("laan"),
                    StreetType("weg"),
                    StreetType("gracht"),
                    StreetType("plein"),
                    StreetType("kade"),
                ),
            ),
        ),
        cities=tuple((c, None) for c in (
            "Amsterdam", "Rotterdam", "Den Haag", "Utrecht", "Eindhoven", "Groningen",
            "Tilburg", "Almere", "Breda", "Nijmegen", "Apeldoorn", "Haarlem", "Arnhem",
            "Enschede", "Amersfoort", "Zaanstad", "Den Bosch", "Zwolle", "Leiden",
            "Maastricht",
        )),
        country_names=("Netherlands", "Nederland", "The Netherlands", "NL"),
        postal_style="nl",
        number_first=False,
        postal_prefix="NL-",
    ),
    Locale(
        code="FR",
        language="fr",
        weight=0.12,
        families=(
            StreetFamily(
                bases=(
                    "de la Paix", "Victor Hugo", "de la République", "Pasteur",
                    "Jean Jaurès", "des Lilas", "du Moulin", "de l'Église", "Voltaire",
                    "Gambetta", "des Écoles", "du Château", "de la Gare", "Émile Zola",
                    "des Fleurs", "de la Liberté", "du Général de Gaulle", "Saint-Michel",
                    "des Acacias", "de Verdun", "Molière", "des Rosiers", "du Stade",
                    "de la Fontaine",
                ),
                types=(
                    StreetType("Rue ", prefix=True),
                    StreetType("Avenue ", "Av. ", prefix=True),
                    StreetType("Boulevard ", "Bd ", prefix=True),
                    StreetType("Place ", "Pl. ", prefix=True),
                    StreetType("Allée ", prefix=True),
                    StreetType("Chemin ", prefix=True),
                    StreetType("Impasse ", prefix=True),
                ),
            ),
        ),
        cities=tuple((c, None) for c in (
            "Paris", "Marseille", "Lyon", "Toulouse", "Nice", "Nantes", "Strasbourg",
            "Montpellier", "Bordeaux", "Lille", "Rennes", "Reims", "Saint-Étienne",
            "Le Havre", "Toulon", "Grenoble", "Dijon", "Angers", "Nîmes",
            "Aix-en-Provence", "Clermont-Ferrand", "Le Mans", "Brest", "Tours",
        )),
        country_names=("France", "FR"),
        postal_style="digits5",
        number_first=True,
        unit_labels=("Apt", "Appt", "Appartement"),
        postal_prefix="F-",
        transliteration="french",
    ),
    Locale(
        code="US",
        language="en",
        weight=0.15,
        families=(
            StreetFamily(
                bases=(
                    "Main", "Oak", "Maple", "Cedar", "Elm", "Washington", "Lake", "Hill",
                    "Pine", "Park", "Sunset", "Lincoln", "Jackson", "Church", "Walnut",
                    "Chestnut", "Highland", "Franklin", "River", "Spring", "Jefferson",
                    "Madison", "Willow", "Meadow", "Ridge", "Forest", "Adams", "Cherry",
                ),
                types=_ENGLISH_TYPES_US,
            ),
        ),
        cities=(
            ("Springfield", "IL"), ("Portland", "OR"), ("Austin", "TX"), ("Denver", "CO"),
            ("Columbus", "OH"), ("Madison", "WI"), ("Salt Lake City", "UT"),
            ("San Diego", "CA"), ("New York", "NY"), ("Boston", "MA"), ("Seattle", "WA"),
            ("Phoenix", "AZ"), ("Atlanta", "GA"), ("Miami", "FL"), ("Nashville", "TN"),
            ("Kansas City", "MO"), ("Santa Fe", "NM"), ("Baton Rouge", "LA"),
            ("Des Moines", "IA"), ("Ann Arbor", "MI"), ("Boise", "ID"), ("Raleigh", "NC"),
            ("Richmond", "VA"), ("Omaha", "NE"), ("Tulsa", "OK"), ("Las Vegas", "NV"),
            ("Fort Worth", "TX"), ("St. Louis", "MO"), ("Chapel Hill", "NC"),
            ("Dover", "DE"), ("Charleston", "WV"), ("Bloomington", "IN"),
        ),
        country_names=("USA", "United States", "US"),
        postal_style="us",
        number_first=True,
        unit_labels=("Apt", "Unit", "Suite", "Ste", "#"),
    ),
    Locale(
        code="GB",
        language="en",
        weight=0.13,
        families=(
            StreetFamily(
                bases=(
                    "High", "Church", "Station", "Victoria", "Park", "Mill", "Queens",
                    "Kings", "Albert", "York", "London", "Green", "Manor", "Windsor",
                    "Richmond", "Grange", "Springfield", "Chester", "Stanley", "Alexandra",
                ),
                types=_ENGLISH_TYPES_GB,
            ),
        ),
        cities=tuple((c, None) for c in (
            "London", "Manchester", "Birmingham", "Leeds", "Glasgow", "Liverpool",
            "Bristol", "Sheffield", "Edinburgh", "Cardiff", "Newcastle upon Tyne",
            "Nottingham", "Leicester", "Brighton", "Oxford", "Cambridge", "York", "Bath",
            "Stoke-on-Trent", "Milton Keynes", "Kingston upon Hull", "Belfast",
        )),
        country_names=("United Kingdom", "UK", "Great Britain"),
        postal_style="gb",
        number_first=True,
        unit_labels=("Flat",),
        unit_before_street=True,
    ),
)

GB_POSTCODE_AREAS: tuple[str, ...] = (
    "LS", "M", "B", "SW", "NW", "E", "N", "G", "L", "BS", "S", "EH", "CF", "NE", "NG",
    "LE", "BN", "OX", "CB", "YO", "BA", "ST", "MK", "HU", "BT",
)


@dataclass(frozen=True)
class RecipientStyle:
    """Material for a recipient line. The line is a distractor, not an output field."""

    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    patterns: tuple[str, ...]


RECIPIENTS: dict[str, RecipientStyle] = {
    "de": RecipientStyle(
        first_names=("Anna", "Lukas", "Sophie", "Jonas", "Lena", "Felix", "Marie", "Jürgen"),
        last_names=("Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Krüger",
                    "Hoffmann"),
        patterns=("{first} {last}", "Herr {last}", "Frau {last}",
                  "c/o {first} {last}", "z. Hd. {first} {last}", "{last} GmbH",
                  "Bäckerei {last}", "{last} & Söhne", "Familie {last}"),
    ),
    "en": RecipientStyle(
        first_names=("James", "Emily", "Oliver", "Sarah", "Daniel", "Grace", "Henry", "Chloe"),
        last_names=("Smith", "Johnson", "Taylor", "Brown", "Wilson", "Clark", "Walker",
                    "Hughes"),
        patterns=("{first} {last}", "Mr {last}", "Ms {last}",
                  "c/o {first} {last}", "Attn: {first} {last}", "{last} Ltd",
                  "{last} & Co", "{last} Hardware Inc."),
    ),
    "fr": RecipientStyle(
        first_names=("Camille", "Louis", "Chloé", "Hugo", "Léa", "Jules", "Manon", "Théo"),
        last_names=("Martin", "Bernard", "Dubois", "Moreau", "Laurent", "Lefèvre", "Roux",
                    "Girard"),
        patterns=("{first} {last}", "M. {last}", "Mme {last}",
                  "c/o {first} {last}", "Boulangerie {last}", "{last} SARL"),
    ),
    "nl": RecipientStyle(
        first_names=("Daan", "Emma", "Sem", "Julia", "Lars", "Sanne", "Bram", "Lotte"),
        last_names=("de Jong", "Jansen", "de Vries", "Bakker", "Visser", "Smit", "Mulder",
                    "Bos"),
        patterns=("{first} {last}", "Dhr. {last}", "Mevr. {last}",
                  "t.a.v. {first} {last}", "Bakkerij {last}", "{last} B.V."),
    ),
}

EXTRA_LINES: dict[str, tuple[str, ...]] = {
    "de": ("2. OG", "3. Stock", "Hinterhaus", "EG links", "Vorderhaus", "1. OG rechts"),
    "en": ("2nd Floor", "3rd Floor", "Rear Building", "Ground Floor"),
    "fr": ("2e étage", "Bâtiment B", "3e étage", "Escalier C"),
    "nl": ("2e verdieping", "3e etage", "Achterhuis"),
}
