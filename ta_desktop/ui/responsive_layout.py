"""Token-sized docks, with child drawers below the approved breakpoints."""
from PySide6.QtCore import QObject, QEvent, QTimer, Qt
from PySide6.QtWidgets import QDockWidget, QFrame, QVBoxLayout, QSizePolicy, QToolBar
from PySide6.QtGui import QAction
from .theme import number

class ResponsiveLayout(QObject):

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.left, self.right = window.findChildren(QDockWidget)[:2]
        self.left.setMinimumWidth(round(number('layout-sidebar-min-width')))
        self.left.setMaximumWidth(round(number('layout-sidebar-max-width')))
        self.right.setMinimumWidth(round(number('layout-inspector-compact-width')))
        self.right.setMaximumWidth(round(number('layout-inspector-width')))
        self.drawers = {}
        self.last_band = None
        toolbar = window.findChildren(QToolBar)[0]
        for side, dock in (('left', self.left), ('right', self.right)):
            frame = QFrame(window)
            frame.setObjectName('inspectorPanel' if side == 'right' else 'projectBrowser')
            layout = QVBoxLayout(frame)
            layout.setContentsMargins(0, 0, 0, 0)
            frame.hide()
            action = QAction(dock.windowTitle(), window)
            action.setVisible(False)
            action.triggered.connect(lambda checked=False, side=side: self.toggle(side))
            toolbar.addAction(action)
            self.drawers[side] = {'frame': frame, 'dock': dock, 'action': action, 'content': dock.widget(), 'detached': False}
        window.installEventFilter(self)
        QTimer.singleShot(0, self.update)

    def toggle(self, side):
        frame = self.drawers[side]['frame']
        frame.setVisible(not frame.isVisible())
        frame.raise_()

    def update(self):
        w = self.window
        band = 0 if w.width() < 900 else 1 if w.width() < 1100 else 2 if w.width() < 1280 else 3
        for side, should_draw in (('left', band == 0), ('right', band < 2)):
            state = self.drawers[side]
            frame = state['frame']
            dock = state['dock']
            content = state['content']
            if should_draw and (not state['detached']):
                content.setParent(frame)
                frame.layout().addWidget(content)
                content.show()
                dock.hide()
                state['detached'] = True
            elif not should_draw and state['detached']:
                frame.hide()
                dock.setWidget(content)
                content.show()
                dock.show()
                state['detached'] = False
            state['action'].setVisible(should_draw)
            if should_draw:
                width = round(number('layout-inspector-compact-width' if side == 'right' else 'layout-sidebar-width'))
                top = w.menuBar().height() + w.findChildren(QToolBar)[0].height()
                frame.setGeometry(w.width() - width if side == 'right' else 0, top, width, max(0, w.height() - top - w.statusBar().height()))
        if band != self.last_band:
            if band >= 2:
                left = 240 if band == 2 else round(number('layout-sidebar-width'))
                right = round(number('layout-inspector-compact-width' if band == 2 else 'layout-inspector-width'))
                w.resizeDocks([self.left, self.right], [left, right], Qt.Orientation.Horizontal)
            elif band == 1:
                w.resizeDocks([self.left], [round(number('layout-sidebar-width'))], Qt.Orientation.Horizontal)
            self.last_band = band

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            QTimer.singleShot(0, self.update)
        return False
