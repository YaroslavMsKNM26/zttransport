"""ZT Transport — збір та обробка даних про транспорт м. Житомира."""
import warnings

# На macOS numpy з бібліотекою Accelerate іноді видає хибні попередження
# «divide by zero / overflow / invalid value encountered in matmul» під час
# матричного множення в scikit-learn, хоча результат коректний (усі значення скінченні).
# Приховуємо лише ці попередження, щоб не засмічувати журнал сервера.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)
