"""Test de mecanismo (v2): evidencia causal del filtrado de errores.

En vez de inferir 'filtrado' de la forma de la curva, lo medimos directo:
inyectamos un error controlado en el CoT_N y medimos
  (i)  si cada compresión c(·) lo conserva o lo descarta, y
  (ii) si conservarlo predice el fallo en el turno siguiente.
Esto convierte una observación correlacional en evidencia del mecanismo y nos
diferencia de la compresión intra-turno.

OPCIONAL respecto de la v1: es el aporte estrella de la v2. Se puede dejar para
una segunda etapa, pero está scaffolded acá.
"""

from .inject import inject_error, error_survives, ErrorInjection

__all__ = ["inject_error", "error_survives", "ErrorInjection"]
