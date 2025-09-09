from sqlalchemy.orm import mapped_column, Mapped
from .base import Base


class Label(Base):
    __tablename__ = 'labels'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each label in CVAT')
    name : Mapped[str] = mapped_column(comment='Name of the label in CVAT')
    color : Mapped[str] = mapped_column(comment='Color of the label in CVAT')
    attributes : Mapped[str] = mapped_column(comment='Attributes associated with the label in CVAT')
