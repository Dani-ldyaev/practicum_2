import json
import sys
import math
import heapq
from enum import Enum
from typing import List, Optional, Dict
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QComboBox,
    QFileDialog,
    QMessageBox,
)
from PyQt5.QtCore import Qt, QTimer, QPoint, QSize
from PyQt5.QtGui import QPainter, QColor, QFont, QPen


class CellState(Enum):
    """Состояния клетки"""

    EMPTY = 0
    WALL = 1
    START = 2
    END = 3
    VISITED_ASTAR = 4
    CURRENT_ASTAR = 5
    PATH_ASTAR = 6
    VISITED_DIJKSTRA = 7
    CURRENT_DIJKSTRA = 8
    PATH_DIJKSTRA = 9


class Algorithm(Enum):
    """Доступные алгоритмы"""

    ASTAR = "A*"
    DIJKSTRA = "Дейкстра"


class Heuristic(Enum):
    """Типы эвристик для A*"""

    MANHATTAN = "manhattan"
    EUCLIDEAN = "euclidean"
    CHEBYSHEV = "chebyshev"


class Cell:
    """Класс клетки сетки"""

    def __init__(self, row: int, col: int, size: int):
        self.row = row
        self.col = col
        self.size = size
        self.state = CellState.EMPTY
        self.g_cost = float("inf")  # стоимость от старта
        self.h_cost = 0  # эвристическая стоимость до цели
        self.f_cost = float("inf")  # общая стоимость
        self.parent = None  # родительская клетка для восстановления пути
        self.visited = False

    @property
    def x(self) -> int:
        return self.col * self.size

    @property
    def y(self) -> int:
        return self.row * self.size

    def reset(self):
        """Сброс состояния клетки"""
        self.g_cost = float("inf")
        self.h_cost = 0
        self.f_cost = float("inf")
        self.parent = None
        self.visited = False
        if self.state not in [CellState.START, CellState.END, CellState.WALL]:
            self.state = CellState.EMPTY

    def get_color(self, colors: Dict, algorithm: Algorithm) -> QColor:
        """Получение цвета клетки на основе состояния"""
        color_map = {
            CellState.EMPTY: colors["empty"],
            CellState.WALL: colors["wall"],
            CellState.START: colors["start"],
            CellState.END: colors["end"],
        }

        # Для A*
        if algorithm == Algorithm.ASTAR:
            color_map.update(
                {
                    CellState.VISITED_ASTAR: colors["visited_astar"],
                    CellState.CURRENT_ASTAR: colors["current_astar"],
                    CellState.PATH_ASTAR: colors["path_astar"],
                }
            )
        # Для Дейкстры
        else:
            color_map.update(
                {
                    CellState.VISITED_DIJKSTRA: colors["visited_dijkstra"],
                    CellState.CURRENT_DIJKSTRA: colors["current_dijkstra"],
                    CellState.PATH_DIJKSTRA: colors["path_dijkstra"],
                }
            )

        return QColor(*color_map.get(self.state, colors["empty"]))

    def __lt__(self, other):
        """Для сравнения в куче"""
        return self.f_cost < other.f_cost


class PathfindingAlgorithm:
    """Базовый класс алгоритма поиска пути"""

    def __init__(self, grid: "Grid"):
        self.grid = grid
        self.open_set = []
        self.closed_set = set()
        self.path = []
        self.finished = False
        self.steps = 0

    def reset(self):
        """Сброс алгоритма"""
        self.open_set = []
        self.closed_set = set()
        self.path = []
        self.finished = False
        self.steps = 0

    def step(self) -> bool:
        """Выполнение одного шага алгоритма"""
        raise NotImplementedError

    def reconstruct_path(self, current: Cell) -> List[Cell]:
        """Восстановление пути"""
        path = []
        while current:
            path.append(current)
            current = current.parent
        return list(reversed(path))

    def get_neighbors(self, cell: Cell, diagonal: bool = False) -> List[Cell]:
        """Получение соседей клетки"""
        neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # вверх, вниз, влево, вправо

        if diagonal:
            directions.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

        for dr, dc in directions:
            new_row, new_col = cell.row + dr, cell.col + dc
            if 0 <= new_row < self.grid.rows and 0 <= new_col < self.grid.cols:
                neighbor = self.grid.cells[new_row][new_col]
                if neighbor.state != CellState.WALL:
                    neighbors.append(neighbor)

        return neighbors


class AStarAlgorithm(PathfindingAlgorithm):
    """Реализация алгоритма A*"""

    def __init__(self, grid: "Grid", heuristic: Heuristic = Heuristic.MANHATTAN):
        super().__init__(grid)
        self.heuristic = heuristic
        self.start = self.grid.start
        self.end = self.grid.end

        # Инициализация начальной клетки
        self.start.g_cost = 0
        self.start.h_cost = self.calculate_heuristic(self.start, self.end)
        self.start.f_cost = self.start.g_cost + self.start.h_cost
        heapq.heappush(self.open_set, (self.start.f_cost, self.steps, self.start))

    def calculate_heuristic(self, a: Cell, b: Cell) -> float:
        """Вычисление эвристической стоимости"""
        if self.heuristic == Heuristic.MANHATTAN:
            return abs(a.row - b.row) + abs(a.col - b.col)
        elif self.heuristic == Heuristic.EUCLIDEAN:
            return math.sqrt((a.row - b.row) ** 2 + (a.col - b.col) ** 2)
        elif self.heuristic == Heuristic.CHEBYSHEV:
            return max(abs(a.row - b.row), abs(a.col - b.col))
        return 0

    def step(self) -> bool:
        """Один шаг алгоритма A*"""
        if not self.open_set or self.finished:
            return False

        # Извлекаем клетку с минимальной f_cost
        _, _, current = heapq.heappop(self.open_set)

        # Если достигли цели
        if current == self.end:
            self.path = self.reconstruct_path(current)
            self.finished = True
            return True

        current.state = CellState.CURRENT_ASTAR
        self.closed_set.add(current)

        # Обрабатываем соседей
        for neighbor in self.get_neighbors(current, self.grid.diagonal_movement):
            if neighbor in self.closed_set:
                continue

            # Вычисляем новую стоимость
            # Для диагональных перемещений используем sqrt(2)
            is_diagonal = (
                abs(current.row - neighbor.row) == 1
                and abs(current.col - neighbor.col) == 1
            )
            move_cost = (
                math.sqrt(2) if is_diagonal and self.grid.diagonal_movement else 1.0
            )

            tentative_g_cost = current.g_cost + move_cost

            if tentative_g_cost < neighbor.g_cost:
                neighbor.parent = current
                neighbor.g_cost = tentative_g_cost
                neighbor.h_cost = self.calculate_heuristic(neighbor, self.end)
                neighbor.f_cost = neighbor.g_cost + neighbor.h_cost
                neighbor.state = CellState.VISITED_ASTAR

                # Добавляем в open_set если еще нет
                found = False
                for i, (f_cost, _, cell) in enumerate(self.open_set):
                    if cell == neighbor:
                        self.open_set[i] = (neighbor.f_cost, self.steps, neighbor)
                        heapq.heapify(self.open_set)
                        found = True
                        break

                if not found:
                    heapq.heappush(
                        self.open_set, (neighbor.f_cost, self.steps, neighbor)
                    )

        self.steps += 1
        return True


class DijkstraAlgorithm(PathfindingAlgorithm):
    """Реализация алгоритма Дейкстры"""

    def __init__(self, grid: "Grid"):
        super().__init__(grid)
        self.start = self.grid.start
        self.end = self.grid.end

        # Инициализация начальной клетки
        self.start.g_cost = 0
        heapq.heappush(self.open_set, (self.start.g_cost, self.steps, self.start))

    def step(self) -> bool:
        """Один шаг алгоритма Дейкстры"""
        if not self.open_set or self.finished:
            return False

        # Извлекаем клетку с минимальной g_cost
        _, _, current = heapq.heappop(self.open_set)

        # Если достигли цели
        if current == self.end:
            self.path = self.reconstruct_path(current)
            self.finished = True
            return True

        current.state = CellState.CURRENT_DIJKSTRA
        current.visited = True

        # Обрабатываем соседей
        for neighbor in self.get_neighbors(current, self.grid.diagonal_movement):
            if neighbor.visited:
                continue

            # Вычисляем новую стоимость
            # Для диагональных перемещений используем sqrt(2)
            is_diagonal = (
                abs(current.row - neighbor.row) == 1
                and abs(current.col - neighbor.col) == 1
            )
            move_cost = (
                math.sqrt(2) if is_diagonal and self.grid.diagonal_movement else 1.0
            )

            tentative_g_cost = current.g_cost + move_cost

            if tentative_g_cost < neighbor.g_cost:
                neighbor.parent = current
                neighbor.g_cost = tentative_g_cost
                neighbor.state = CellState.VISITED_DIJKSTRA

                # Добавляем в open_set если еще нет
                found = False
                for i, (cost, _, cell) in enumerate(self.open_set):
                    if cell == neighbor:
                        self.open_set[i] = (neighbor.g_cost, self.steps, neighbor)
                        heapq.heapify(self.open_set)
                        found = True
                        break

                if not found:
                    heapq.heappush(
                        self.open_set, (neighbor.g_cost, self.steps, neighbor)
                    )

        self.steps += 1
        return True


class Grid(QWidget):
    """Класс сетки"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.cell_size = config.get("cell_size", 20)
        self.rows = config.get("grid_size", [40, 50])[0]
        self.cols = config.get("grid_size", [40, 50])[1]
        self.diagonal_movement = config.get("diagonal_movement", False)

        # Устанавливаем фиксированный размер
        self.setFixedSize(self.cols * self.cell_size, self.rows * self.cell_size)

        self.cells: List[List[Cell]] = []
        self.start: Optional[Cell] = None
        self.end: Optional[Cell] = None
        self.drawing_wall = False
        self.dragging_start = False
        self.dragging_end = False

        self.current_algorithm = Algorithm.ASTAR

        self.init_grid()

    def init_grid(self):
        """Инициализация сетки"""
        self.cells = []
        for row in range(self.rows):
            cell_row = []
            for col in range(self.cols):
                cell = Cell(row, col, self.cell_size)
                cell_row.append(cell)
            self.cells.append(cell_row)

        # Устанавливаем старт и финиш
        start_row, start_col = self.rows // 2, self.cols // 4
        end_row, end_col = self.rows // 2, 3 * self.cols // 4

        self.start = self.cells[start_row][start_col]
        self.end = self.cells[end_row][end_col]
        self.start.state = CellState.START
        self.end.state = CellState.END

    def reset(self):
        """Сброс сетки"""
        for row in self.cells:
            for cell in row:
                cell.reset()
        self.start.state = CellState.START
        self.end.state = CellState.END
        self.update()

    def clear_walls(self):
        """Очистка стен"""
        for row in self.cells:
            for cell in row:
                if cell.state == CellState.WALL:
                    cell.state = CellState.EMPTY
                    cell.reset()
        self.update()

    def clear_path(self):
        """Очистка пути"""
        for row in self.cells:
            for cell in row:
                if cell.state in [
                    CellState.VISITED_ASTAR,
                    CellState.CURRENT_ASTAR,
                    CellState.PATH_ASTAR,
                    CellState.VISITED_DIJKSTRA,
                    CellState.CURRENT_DIJKSTRA,
                    CellState.PATH_DIJKSTRA,
                ]:
                    cell.state = CellState.EMPTY
                    cell.reset()
        self.start.state = CellState.START
        self.end.state = CellState.END
        self.update()

    def get_cell_at_pos(self, pos: QPoint) -> Optional[Cell]:
        """Получение клетки по позиции"""
        row = pos.y() // self.cell_size
        col = pos.x() // self.cell_size
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return self.cells[row][col]
        return None

    def mousePressEvent(self, event):
        """Обработка нажатия мыши"""
        cell = self.get_cell_at_pos(event.pos())
        if not cell:
            return

        if event.button() == Qt.LeftButton:
            if cell == self.start:
                self.dragging_start = True
            elif cell == self.end:
                self.dragging_end = True
            elif cell.state == CellState.EMPTY:
                cell.state = CellState.WALL
                self.drawing_wall = True
            elif cell.state == CellState.WALL:
                cell.state = CellState.EMPTY
                self.drawing_wall = True

        elif event.button() == Qt.RightButton:
            if cell.state == CellState.WALL:
                cell.state = CellState.EMPTY

    def mouseMoveEvent(self, event):
        """Обработка движения мыши"""
        cell = self.get_cell_at_pos(event.pos())
        if not cell:
            return

        if self.dragging_start and cell.state != CellState.END:
            old_start = self.start
            old_start.state = CellState.EMPTY
            old_start.reset()
            self.start = cell
            self.start.state = CellState.START

        elif self.dragging_end and cell.state != CellState.START:
            old_end = self.end
            old_end.state = CellState.EMPTY
            old_end.reset()
            self.end = cell
            self.end.state = CellState.END

        elif self.drawing_wall and cell.state not in [CellState.START, CellState.END]:
            if event.buttons() & Qt.LeftButton:
                cell.state = CellState.WALL

    def mouseReleaseEvent(self, event):
        """Обработка отпускания мыши"""
        self.drawing_wall = False
        self.dragging_start = False
        self.dragging_end = False
        self.update()

    def paintEvent(self, event):
        """Отрисовка сетки"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Фон
        bg_color = self.config["colors"]["background"]
        painter.fillRect(self.rect(), QColor(*bg_color))

        # Отрисовка клеток
        for row in self.cells:
            for cell in row:
                color = cell.get_color(self.config["colors"], self.current_algorithm)
                painter.fillRect(cell.x, cell.y, cell.size, cell.size, color)

                # Границы клеток
                painter.setPen(QPen(QColor(*self.config["colors"]["grid"]), 1))
                painter.drawRect(cell.x, cell.y, cell.size, cell.size)

        # Информация об алгоритме
        painter.setPen(QPen(Qt.white, 2))
        painter.setFont(QFont("Arial", 10))
        painter.drawText(10, 20, f"Алгоритм: {self.current_algorithm.value}")

    def sizeHint(self) -> QSize:
        """Предпочтительный размер виджета"""
        return QSize(self.cols * self.cell_size, self.rows * self.cell_size)

    def minimumSizeHint(self) -> QSize:
        """Минимальный размер виджета"""
        return QSize(self.cols * self.cell_size, self.rows * self.cell_size)


class Simulation:
    """Класс симуляции, управляет обновлением состояния"""

    def __init__(self, grid: Grid, config: Dict):
        self.grid = grid
        self.config = config
        self.algorithm: Optional[PathfindingAlgorithm] = None
        self.current_algorithm = Algorithm.ASTAR
        self.heuristic = Heuristic(config.get("heuristic", "manhattan"))
        self.running = False
        self.speed = config.get("animation_speed", 30)

    def set_algorithm(self, algorithm: Algorithm):
        """Установка алгоритма"""
        self.current_algorithm = algorithm
        self.grid.current_algorithm = algorithm
        self.reset()

    def set_heuristic(self, heuristic: Heuristic):
        """Установка эвристики"""
        self.heuristic = heuristic
        if isinstance(self.algorithm, AStarAlgorithm):
            self.algorithm.heuristic = heuristic

    def start(self):
        """Запуск симуляции"""
        if self.algorithm and not self.algorithm.finished:
            self.running = True
        else:
            self.reset()
            self.running = True

    def stop(self):
        """Остановка симуляции"""
        self.running = False

    def reset(self):
        """Сброс симуляции"""
        self.running = False
        self.grid.clear_path()
        self.grid.update()

        if self.current_algorithm == Algorithm.ASTAR:
            self.algorithm = AStarAlgorithm(self.grid, self.heuristic)
        else:
            self.algorithm = DijkstraAlgorithm(self.grid)

    def update(self):
        """Обновление состояния"""
        if self.running and self.algorithm and not self.algorithm.finished:
            if self.algorithm.step():
                # Если алгоритм завершился, отображаем путь
                if self.algorithm.finished and self.algorithm.path:
                    for cell in self.algorithm.path:
                        if self.current_algorithm == Algorithm.ASTAR:
                            cell.state = CellState.PATH_ASTAR
                        else:
                            cell.state = CellState.PATH_DIJKSTRA
                    self.running = False
            self.grid.update()

    def is_finished(self) -> bool:
        """Проверка завершения"""
        return self.algorithm and self.algorithm.finished

    def get_stats(self) -> Dict:
        """Получение статистики"""
        if not self.algorithm:
            return {}

        path_length = 0
        if self.algorithm.path:
            # Вычисляем длину пути с учетом диагональных перемещений
            for i in range(len(self.algorithm.path) - 1):
                current = self.algorithm.path[i]
                next_cell = self.algorithm.path[i + 1]
                if (
                    abs(current.row - next_cell.row) == 1
                    and abs(current.col - next_cell.col) == 1
                ):
                    path_length += math.sqrt(2)
                else:
                    path_length += 1

        return {
            "steps": self.algorithm.steps,
            "path_length": round(path_length, 2),
            "visited": (
                len(self.algorithm.closed_set)
                if hasattr(self.algorithm, "closed_set")
                else 0
            ),
        }


class Manager(QMainWindow):
    """Главный управляющий класс"""

    def __init__(self, config_path: str = "config.json"):
        super().__init__()

        # Загрузка конфигурации
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        except FileNotFoundError:
            # Создаем конфигурацию по умолчанию
            self.config = {
                "window_size": [1200, 800],
                "grid_size": [40, 50],
                "cell_size": 20,
                "colors": {
                    "background": [30, 30, 30],
                    "grid": [60, 60, 60],
                    "start": [0, 255, 0],
                    "end": [255, 0, 0],
                    "wall": [100, 100, 100],
                    "empty": [40, 40, 40],
                    "visited_astar": [100, 200, 255],
                    "current_astar": [255, 255, 0],
                    "path_astar": [0, 255, 255],
                    "visited_dijkstra": [255, 100, 200],
                    "current_dijkstra": [255, 200, 100],
                    "path_dijkstra": [200, 100, 255],
                },
                "animation_speed": 30,
                "default_algorithm": "A*",
                "heuristic": "manhattan",
                "diagonal_movement": False,
                "maze_file": "maze.txt",
            }
            # Сохраняем конфигурацию по умолчанию
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2)

        self.init_ui()
        self.init_simulation()
        self.setup_timer()

    def init_ui(self):
        """Инициализация интерфейса"""
        self.setWindowTitle("Алгоритмы поиска пути: A* и Дейкстра")
        self.setGeometry(
            100, 100, self.config["window_size"][0], self.config["window_size"][1]
        )

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Сетка
        self.grid = Grid(self.config)
        main_layout.addWidget(self.grid)

        # Панель управления
        control_panel = self.create_control_panel()
        main_layout.addLayout(control_panel)

    def create_control_panel(self) -> QHBoxLayout:
        """Создание панели управления"""
        layout = QHBoxLayout()

        # Кнопки управления
        self.start_btn = QPushButton("▶ Старт")
        self.start_btn.clicked.connect(self.start_simulation)
        layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("⏸ Пауза")
        self.stop_btn.clicked.connect(self.stop_simulation)
        self.stop_btn.setEnabled(False)
        layout.addWidget(self.stop_btn)

        self.reset_btn = QPushButton("↺ Сброс")
        self.reset_btn.clicked.connect(self.reset_simulation)
        layout.addWidget(self.reset_btn)

        # Выбор алгоритма
        layout.addWidget(QLabel("Алгоритм:"))
        self.algo_combo = QComboBox()
        self.algo_combo.addItems(["A*", "Дейкстра"])
        self.algo_combo.currentTextChanged.connect(self.change_algorithm)
        layout.addWidget(self.algo_combo)

        # Выбор эвристики
        layout.addWidget(QLabel("Эвристика:"))
        self.heuristic_combo = QComboBox()
        self.heuristic_combo.addItems(["Манхэттен", "Евклидова", "Чебышева"])
        self.heuristic_combo.currentTextChanged.connect(self.change_heuristic)
        layout.addWidget(self.heuristic_combo)

        # Диагональное движение
        self.diagonal_cb = QPushButton("Диагонали: Выкл")
        self.diagonal_cb.clicked.connect(self.toggle_diagonal)
        layout.addWidget(self.diagonal_cb)

        # Загрузка лабиринта
        load_btn = QPushButton("📂 Загрузить лабиринт")
        load_btn.clicked.connect(self.load_maze)
        layout.addWidget(load_btn)

        # Очистка стен
        clear_btn = QPushButton("🧹 Очистить стены")
        clear_btn.clicked.connect(self.grid.clear_walls)
        layout.addWidget(clear_btn)

        # Статистика
        self.stats_label = QLabel("Шагов: 0 | Длина пути: 0 | Посещено: 0")
        self.stats_label.setStyleSheet("color: white; font-weight: bold;")
        layout.addWidget(self.stats_label)

        return layout

    def init_simulation(self):
        """Инициализация симуляции"""
        self.simulation = Simulation(self.grid, self.config)
        default_algo = Algorithm(self.config.get("default_algorithm", "A*"))
        self.simulation.set_algorithm(default_algo)
        self.algo_combo.setCurrentText(default_algo.value)

    def setup_timer(self):
        """Настройка таймера для анимации"""
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(1000 // self.config.get("animation_speed", 30))

    def start_simulation(self):
        """Запуск симуляции"""
        self.simulation.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def stop_simulation(self):
        """Остановка симуляции"""
        self.simulation.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def reset_simulation(self):
        """Сброс симуляции"""
        self.simulation.reset()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.update_stats()

    def update_simulation(self):
        """Обновление симуляции"""
        self.simulation.update()
        self.update_stats()

    def change_algorithm(self, algo_name: str):
        """Изменение алгоритма"""
        algorithm = Algorithm.ASTAR if algo_name == "A*" else Algorithm.DIJKSTRA
        self.simulation.set_algorithm(algorithm)

    def change_heuristic(self, heuristic_name: str):
        """Изменение эвристики"""
        heuristic_map = {
            "Манхэттен": Heuristic.MANHATTAN,
            "Евклидова": Heuristic.EUCLIDEAN,
            "Чебышева": Heuristic.CHEBYSHEV,
        }
        heuristic = heuristic_map.get(heuristic_name, Heuristic.MANHATTAN)
        self.simulation.set_heuristic(heuristic)

    def toggle_diagonal(self):
        """Переключение диагонального движения"""
        self.grid.diagonal_movement = not self.grid.diagonal_movement
        state = "Вкл" if self.grid.diagonal_movement else "Выкл"
        self.diagonal_cb.setText(f"Диагонали: {state}")
        self.grid.update()

    def load_maze(self):
        """Загрузка лабиринта из файла"""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл лабиринта", "", "Text Files (*.txt);;All Files (*)"
        )

        if filename:
            self.load_maze_from_file(filename)

    def load_maze_from_file(self, filename: str):
        """Загрузка лабиринта из текстового файла"""
        try:
            with open(filename, "r", encoding="utf-8") as f:
                lines = [line.rstrip("\n") for line in f.readlines()]

            if not lines:
                QMessageBox.warning(self, "Ошибка", "Файл пуст")
                return

            # Сбрасываем симуляцию
            self.reset_simulation()
            self.grid.clear_walls()

            # Определяем размеры лабиринта
            maze_rows = len(lines)
            maze_cols = max(len(line) for line in lines)

            # Проверяем, помещается ли лабиринт в сетку
            if maze_rows > self.grid.rows or maze_cols > self.grid.cols:
                QMessageBox.warning(
                    self,
                    "Ошибка",
                    f"Лабиринт слишком большой. Максимум: {self.grid.rows}x{self.grid.cols}",
                )
                return

            # Центрируем лабиринт в сетке
            start_row = (self.grid.rows - maze_rows) // 2
            start_col = (self.grid.cols - maze_cols) // 2

            for i, line in enumerate(lines):
                for j, char in enumerate(line):
                    row = start_row + i
                    col = start_col + j

                    if 0 <= row < self.grid.rows and 0 <= col < self.grid.cols:
                        cell = self.grid.cells[row][col]

                        if char == "#":
                            cell.state = CellState.WALL
                        elif char == "S" or char == "s":
                            # Убираем старый старт
                            if self.grid.start:
                                old_start = self.grid.start
                                old_start.state = CellState.EMPTY
                                old_start.reset()
                            self.grid.start = cell
                            cell.state = CellState.START
                        elif char == "E" or char == "e":
                            # Убираем старый финиш
                            if self.grid.end:
                                old_end = self.grid.end
                                old_end.state = CellState.EMPTY
                                old_end.reset()
                            self.grid.end = cell
                            cell.state = CellState.END
                        elif char == "." or char == " ":
                            cell.state = CellState.EMPTY

            self.grid.update()
            QMessageBox.information(self, "Успех", f"Лабиринт загружен из {filename}")

        except Exception as e:
            QMessageBox.critical(
                self, "Ошибка", f"Не удалось загрузить лабиринт: {str(e)}"
            )

    def update_stats(self):
        """Обновление статистики"""
        stats = self.simulation.get_stats()
        self.stats_label.setText(
            f"Шагов: {stats.get('steps', 0)} | "
            f"Длина пути: {stats.get('path_length', 0)} | "
            f"Посещено: {stats.get('visited', 0)}"
        )

    def keyPressEvent(self, event):
        """Обработка нажатия клавиш"""
        if event.key() == Qt.Key_Space:
            if self.simulation.running:
                self.stop_simulation()
            else:
                self.start_simulation()
        elif event.key() == Qt.Key_R:
            self.reset_simulation()
        elif event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() == Qt.Key_C:
            self.grid.clear_walls()
        elif event.key() == Qt.Key_P:
            self.grid.clear_path()

    def closeEvent(self, event):
        """Обработка закрытия окна"""
        self.timer.stop()
        event.accept()


def main():
    """Главная функция"""
    app = QApplication(sys.argv)

    # Установка стиля
    app.setStyle("Fusion")

    # Создание и запуск приложения
    manager = Manager()
    manager.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()