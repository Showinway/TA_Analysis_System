"""Qt adapter for docs/frontend/tokens.css; no independent visual constants."""
import re
from pathlib import Path
from functools import lru_cache
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont, QColor, QIcon, QPixmap, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QStyledItemDelegate

@lru_cache(maxsize=1)
def tokens():
    path = Path(__file__).resolve().parents[2] / 'docs/frontend/tokens.css'
    text = re.sub(r'/\*.*?\*/', '', path.read_text(encoding='utf-8'), flags=re.S)
    raw = dict(re.findall(r'--([\w-]+)\s*:\s*([^;]+);', text))
    def resolve(value):
        return re.sub(r'var\(--([\w-]+)\)', lambda m: resolve(raw[m[1]].strip()), value.strip())
    return {key: resolve(value) for key,value in raw.items()}

def token(name):
    return tokens()[name.removeprefix('--')]

def number(name):
    return float(token(name).removesuffix('px'))

def font(role='body', *, mono=False, weight='regular', size=None):
    f = QFont()
    f.setFamilies([p.strip().strip('"') for p in token('font-mono' if mono else 'font-sans').split(',')])
    f.setPixelSize(round(number('font-size-'+role) if size is None else size))
    f.setWeight(QFont.Weight(int(number('font-weight-'+weight))))
    return f

def data_color(window, key):
    colors = window.project.view.layout.setdefault('data_colors', {})
    if key not in colors:
        colors[key] = len(colors) % 8 + 1
    return token('data-color-'+str(colors[key]))

def icon(name, role='color-text', size='size-icon-md'):
    path=Path(__file__).resolve().parents[1]/'resources/icons'/name
    svg=re.sub(r'#[0-9a-fA-F]{3,8}\b',lambda match: token('color-surface') if match[0].lower() in ('#fff','#ffffff','#ffffffff') else token(role),path.read_text(encoding='utf-8'))
    pixmap=QPixmap(round(number(size)),round(number(size)));pixmap.fill(Qt.GlobalColor.transparent)
    painter=QPainter(pixmap);QSvgRenderer(svg.encode()).render(painter);painter.end()
    return QIcon(pixmap)

class NumericDelegate(QStyledItemDelegate):
    def initStyleOption(self,option,index):
        super().initStyleOption(option,index)
        try: float(option.text.replace(',','').rstrip('%'))
        except ValueError: return
        option.font=font(mono=True)
        option.displayAlignment=Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter

def build_qss(scale=1):
    css=r'''
QWidget { background: transparent; font-family: @font-sans@; font-size: @font-size-body@; font-weight: @font-weight-regular@; color: @color-text@; }
QMainWindow { background: @color-bg@; }
QDialog { background: @color-surface@; border-radius: @radius-xl@; }
QLabel[textRole="title"] { font-size: @font-size-title@; font-weight: @font-weight-semibold@; }
QLabel[textRole="section"], QDockWidget { font-size: @font-size-section@; font-weight: @font-weight-semibold@; }
QDockWidget { font-family: "Noto Sans SC"; }
QLabel[textRole="helper"], QStatusBar { font-size: @font-size-aux@; color: @color-text-secondary@; }
QLabel[statusRole="error"] { color: @color-text-danger@; }
QMenuBar, QToolBar { background: @color-surface@; border: 0; spacing: @space-2@; }
QMenuBar { font-size: @font-size-control@; }
QToolBar { min-height: @toolbar-content-height@; max-height: @toolbar-content-height@; border-bottom: @panel-border@; padding: @space-1@; }
QToolBar QToolButton, QTabWidget#mainNavigation QTabBar::tab { font-size: @font-size-section@; }
QDockWidget::title { padding: @space-2@ @space-3@; background: @panel-bg@; }
QDockWidget, QWidget#projectBrowser, QWidget#inspectorPanel, QScrollArea#taskScroll { background: @panel-bg@; }
QMainWindow::separator { width: @separator-content-size@; height: @layout-splitter-size@; background: @panel-bg@; border-left: @panel-border@; }
QMainWindow::separator:hover { background: @color-surface-hover@; }
QTabWidget::pane { border: 0; background: @color-surface@; }
QTabWidget#taskParameters::pane, QTabWidget#taskParameters QStackedWidget { background: @panel-bg@; }
QTabBar { background: @panel-bg@; border-radius: @radius-none@; }
QTabBar::tab { height: @tab-content-height@; padding: 0 @tabs-item-padding-x@; margin-right: @tabs-item-gap@; border: 1px solid transparent; border-radius: @radius-md@; font-size: @font-size-control@; font-weight: @font-weight-medium@; color: @color-text-secondary@; }
QTabBar QToolButton { padding: 0; border: 0; min-width: @size-icon-md@; max-width: @size-icon-md@; min-height: @tabs-height@; max-height: @tabs-height@; background: @panel-bg@; border-radius: 0; }
QToolButton#qt_toolbar_ext_button, QToolButton#qt_menubar_ext_button { padding: 0; border: 0; min-width: @size-icon-md@; max-width: @size-icon-md@; }
QTabBar::tab:hover { background: @color-surface-hover@; }
QTabBar::tab:selected { background: @tabs-item-active-bg@; color: @tabs-item-active-color@; border-color: @color-border@; }
QTabWidget#taskParameters QTabBar::tab { padding: 0 @space-1@; margin-right: 0; }
QTabWidget#taskParameters QTabBar::tab { font-size: @font-size-title@; }
QTabWidget#taskParameters QTabBar::tab:selected { font-weight: @font-weight-semibold@; }
QWidget#inspectorPanel QLabel { font-size: @font-size-section@; }
QWidget#inspectorPanel QPushButton, QWidget#inspectorPanel QToolButton, QWidget#inspectorPanel QCheckBox, QWidget#inspectorPanel QRadioButton, QWidget#inspectorPanel QComboBox, QWidget#inspectorPanel QLineEdit, QWidget#inspectorPanel QSpinBox, QWidget#inspectorPanel QDoubleSpinBox { font-size: @font-size-body@; }
QPushButton, QToolButton { min-height: @button-content-height@; max-height: @button-content-height@; padding: 0 @button-padding-x@; border: @button-border@; border-radius: @button-radius@; background: @button-bg@; color: @button-color@; font-size: @font-size-control@; font-weight: @font-weight-medium@; }
QToolButton { padding-left: @space-2@; padding-right: @space-2@; }
QPushButton:hover, QToolButton:hover { background: @color-surface-hover@; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked, QToolButton:checked { background: @color-surface-selected@; color: @color-text-accent@; border-color: @color-border-accent@; }
QPushButton[variant="primary"] { min-height: @primary-content-height@; max-height: @primary-content-height@; background: @button-primary-bg@; color: @button-primary-color@; border-color: @color-accent@; }
QPushButton[variant="primary"]:hover { background: @button-primary-hover-bg@; }
QPushButton[variant="primary"]:pressed { background: @color-accent-active@; }
QPushButton[variant="danger"] { color: @button-danger-color@; border-color: @button-danger-border@; }
QPushButton[variant="danger"]:hover { background: @color-danger-bg@; }
QPushButton[variant="ghost"] { background: transparent; border-color: transparent; }
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled { background: @color-surface-disabled@; color: @color-text-muted@; }
QPushButton:focus, QToolButton:focus { border: 2px solid @color-focus@; min-height: @button-focus-height@; max-height: @button-focus-height@; }
QPushButton[variant="primary"]:focus { min-height: @primary-focus-height@; max-height: @primary-focus-height@; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { min-height: @input-content-height@; max-height: @input-content-height@; padding: 0 @input-padding-x@; border: @input-border@; border-radius: @input-radius@; background: @input-bg@; font-size: @font-size-control@; font-weight: @font-weight-medium@; }
QSpinBox, QDoubleSpinBox { font-family: @font-mono@; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 2px solid @color-focus@; min-height: @input-focus-height@; max-height: @input-focus-height@; }
QAbstractSpinBox QLineEdit { min-height: 0; max-height: 16777215px; border: 0; padding: 0; background: transparent; font-family: @font-mono@; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: @size-icon-sm@; border: 0; background: transparent; }
QComboBox::drop-down { width: @size-icon-md@; border: 0; }
QComboBox QAbstractItemView { background: @color-surface@; border: @input-border@; padding: @space-1@; font-size: @font-size-control@; selection-background-color: @color-surface-selected@; selection-color: @color-text-accent@; }
QComboBox QAbstractItemView::item { min-height: @size-list-item@; padding: 0 @space-2@; }
QGroupBox { font-size: @font-size-section@; font-weight: @font-weight-semibold@; border: 0; border-radius: @radius-none@; margin-top: @size-button-lg@; background: transparent; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; top: 0; left: 0; padding: @space-2@ 0; background: transparent; }
QGroupBox[flatSection="true"] { margin-top: 0; }
QGroupBox[toggleSwitch="true"] { border-top: @border-width-sm@ solid @color-border-subtle@; }
QGroupBox[objectCard="true"] { border: @card-border@; border-radius: @card-radius@; padding: @card-padding@; background: @card-bg@; }
QGroupBox[folded="true"], QGroupBox[switchFolded="true"] { border: 0; background: transparent; padding: 0; }
QGroupBox::indicator, QCheckBox::indicator, QAbstractItemView::indicator { width: @indicator-content-size@; height: @indicator-content-size@; border: @input-border@; border-radius: @radius-sm@; background: @color-surface@; }
QGroupBox::indicator:checked, QCheckBox::indicator:checked, QAbstractItemView::indicator:checked { background: @color-accent@; border-color: @color-accent@; image: url("@icons@/check-white.svg"); }
QGroupBox::indicator:indeterminate, QCheckBox::indicator:indeterminate, QAbstractItemView::indicator:indeterminate { background: @color-accent@; border-color: @color-accent@; image: url("@icons@/check-partial.svg"); }
QCheckBox, QRadioButton { spacing: @space-2@; font-size: @font-size-control@; }
QRadioButton::indicator { width: @indicator-content-size@; height: @indicator-content-size@; border: @input-border@; border-radius: @radius-lg@; background: @color-surface@; }
QRadioButton::indicator:checked { image: url("@icons@/radio-dot.svg"); }
QGroupBox[toggleSwitch="true"]::indicator { width: @space-8@; height: @size-icon-sm@; border: 0; background: transparent; image: url("@icons@/switch-off.svg"); }
QGroupBox[toggleSwitch="true"]::indicator:checked { image: url("@icons@/switch-on.svg"); }
QTableWidget, QListWidget { background: @color-surface@; border: @table-border@; gridline-color: @table-grid-color@; }
QHeaderView::section { height: @size-table-header@; background: @table-header-bg@; border: 0; color: @color-text-secondary@; padding: 0 @space-2@; font-size: @font-size-body@; font-weight: @font-weight-semibold@; }
QTableWidget::item { padding: 0 @space-2@; }
QTreeWidget { background: @tree-bg@; border: 0; font-size: @font-size-body@; }
QTreeWidget::branch:has-children:closed { image: url("@icons@/tree-closed.svg"); width: @size-icon-sm@; height: @size-icon-sm@; }
QTreeWidget::branch:has-children:open { image: url("@icons@/tree-open.svg"); width: @size-icon-sm@; height: @size-icon-sm@; }
QTreeWidget::item { height: @tree-row-height@; padding: 0; border: 0; }
QTreeWidget::item:hover { background: @tree-row-hover-bg@; }
QTreeWidget::item:selected { background: @tree-row-selected-bg@; color: @tree-row-selected-color@; }
QTreeWidget::item:focus { outline: 2px solid @color-focus@; }
QTableWidget::item:selected, QListWidget::item:selected { background: @color-surface-selected@; color: @color-text-accent@; }
QListWidget::item { min-height: @size-list-item@; padding: 0 @space-2@; }
QMenu, QToolTip { background: @color-surface@; border: @panel-border@; border-radius: @radius-sm@; padding: @space-1@; font-size: @font-size-control@; }
QMenu::item { padding: @space-2@ @space-3@; }
QMenu::item:selected { background: @color-surface-hover@; }
QToolTip { font-size: @font-size-caption@; }
QProgressBar { border: @input-border@; border-radius: @radius-sm@; background: @color-surface@; min-height: @space-3@; text-align: center; }
QProgressBar::chunk { background: @color-accent@; }
QScrollArea { border: 0; }
QScrollBar:vertical { width: @space-3@; background: transparent; }
QScrollBar:horizontal { height: @space-3@; background: transparent; }
QScrollBar::handle { background: @color-border-strong@; border-radius: @radius-sm@; min-height: @space-6@; min-width: @space-6@; }
QScrollBar::handle:hover { background: @color-text-secondary@; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QPlainTextEdit { background: @color-surface@; border: @input-border@; border-radius: @input-radius@; padding: @space-2@; }
QSplitter::handle { width: @layout-splitter-size@; height: @layout-splitter-size@; background: @color-border@; }
QSlider::groove:horizontal { height: @space-1@; background: @color-border@; }
QSlider::handle:horizontal { width: @size-icon-sm@; margin: -4px 0; border-radius: @radius-lg@; background: @color-accent@; }
'''
    derived={key:f'{number(outer)-2*number(border):g}px' for key,outer,border in (
        ('tab-content-height','tabs-height','border-width-sm'),('button-content-height','button-height','border-width-sm'),
        ('primary-content-height','size-button-lg','border-width-sm'),('input-content-height','input-height','border-width-sm'),
        ('button-focus-height','button-height','border-width-md'),('primary-focus-height','size-button-lg','border-width-md'),
        ('input-focus-height','input-height','border-width-md'))}
    derived['separator-content-size']=f'{number("layout-splitter-size")-number("border-width-sm"):g}px'
    derived['indicator-content-size']=f'{number("size-checkbox")-2*number("border-width-sm"):g}px'
    derived['toolbar-content-height']=f'{number("layout-topbar-height")-2*number("space-1")-number("border-width-sm"):g}px'
    css=re.sub(r'@([\w-]+)@',lambda m: (Path(__file__).resolve().parents[1]/'resources/icons').as_posix() if m[1]=='icons' else (derived[m[1]] if m[1] in derived else token(m[1])),css)
    css = re.sub(r'(\d+(?:\.\d+)?px)\s+(#[0-9a-fA-F]+)',r'\1 solid \2',css)
    return re.sub(r'(\d+(?:\.\d+)?)px',lambda m:f'{float(m[1])*scale:g}px',css)


def style_grid(axis):
    """Use a distinct semantic pen only for grid-length tick lines."""
    if getattr(axis,"_token_grid",False):return
    original=axis.drawPicture
    def draw(painter,axis_spec,ticks,text):
        if axis.grid:
            from pyqtgraph import mkPen
            pen=mkPen(token("color-chart-grid"),width=number("border-width-sm"))
            length=abs(axis.style.get("tickLength",0))
            ticks=[(pen if abs(p1.x()-p2.x())+abs(p1.y()-p2.y())>length else old,p1,p2)
                   for old,p1,p2 in ticks]
        return original(painter,axis_spec,ticks,text)
    axis.drawPicture=draw
    axis._token_grid=True


def outside_legend(plot):
    """Reserve plot-item space above the data rectangle for an existing legend."""
    legend=plot.legend
    if legend is None or getattr(legend,"_token_outside",False):return
    legend.setParentItem(plot)
    legend.anchor((1,0),(1,0),offset=(-number("space-2"),0))
    def update():
        height=legend.boundingRect().height()+number("space-1") if legend.items else 1
        margins=plot.layout.getContentsMargins()
        if margins[1]!=height:
            plot.layout.setContentsMargins(margins[0],height,margins[2],margins[3])
    legend.geometryChanged.connect(update)
    legend._token_outside=True
    update()
