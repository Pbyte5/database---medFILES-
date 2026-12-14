
import pandas as pd
from pathlib import Path
g = Path('data/gold')
maestro = pd.read_parquet(g / 'medicamentos_maestro.parquet')
comp = pd.read_parquet(g / 'medicamentos_composicion.parquet')
ficha = pd.read_parquet(g / 'atc_ficha_clinica.parquet')
inter = pd.read_parquet(g / 'atc_interacciones.parquet')
dup = pd.read_parquet(g / 'atc_duplicidades.parquet')
ger = pd.read_parquet(g / 'atc_geriatria.parquet')

vig = maestro[maestro['estadoregistro'] == 'Vigente']
print('1. Duplicados CUM en maestro:', maestro.duplicated(['expedientecum','consecutivocum']).sum())
print('2. CUMs con puntos:', maestro['expedientecum'].str.contains(r'\.', regex=True,
na=False).sum())
print('3. Vigentes sin CIMA ni FDA:', int((~vig['tiene_cima'] & ~vig['tiene_fda']).sum()), '/',
len(vig))
print('4. Composicion cantidad<=0 / nulos:', int((comp['cantidad']<=0).sum()), '/',
int(comp['cantidad'].isna().sum()))
print('5. Teratogenia formato A,B o C (D/X):',
int(ficha['teratogenia_cima'].fillna('').str.startswith('A,B o C').sum()))
print('6. URLs CIMA invalidas (fictec/prosp):',
    int((~ficha['url_fictec_cima'].dropna().str.startswith('https://')).sum()), '/',
    int((~ficha['url_prosp_cima'].dropna().str.startswith('https://')).sum()))
print('7. Geriatria con alerta_geriatria nula:', int(ger['alerta_geriatria'].isna().sum()))
print('8. Interacciones self-loop por prefijo:',
    int(sum(str(b).startswith(str(a)) or str(a).startswith(str(b)) for a,b in zip(inter['atc'],
    inter['atc_interaccion']))))
print('9. Duplicidades con atc_duplicidad nula:', int(dup['atc_duplicidad'].isna().sum()))