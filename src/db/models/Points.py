import sqlalchemy as sa
from sqlalchemy.orm import relationship
from sqlalchemy.orm import mapped_column, Mapped
from .base import Base
from .Annotation import Annotation


class Point(Base):
    __tablename__ = 'points'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier for each point in CVAT')
    x : Mapped[float] = mapped_column(comment='X coordinate of the point in the image')
    y : Mapped[float] = mapped_column(comment='Y coordinate of the point in the image')

    annotation_id : Mapped[int] = mapped_column(sa.ForeignKey('annotations.id'))
    annotation : Mapped["Annotation"] = relationship(back_populates="points")
