import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from .base import Base
from .Label import Label
from .Image import Image
from .Point import Point


class Annotation(Base):
    __tablename__ = 'annotations'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each annotation in CVAT')

    image_id : Mapped[int] = mapped_column(sa.ForeignKey('images.id'))
    image : Mapped["Image"] = relationship(back_populates="annotations")

    label_id : Mapped[int] = mapped_column(sa.ForeignKey('labels.id'))
    label : Mapped["Label"] = relationship(back_populates="annotations")

    points : Mapped[list["Point"]] = relationship(back_populates="annotation")
