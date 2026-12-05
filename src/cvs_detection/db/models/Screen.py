import sqlalchemy as sa
from sqlalchemy.orm import mapped_column, Mapped
from .base import Base
from typing import Dict

class Screen(Base):
    __tablename__ = 'screens'

    id : Mapped[int] = mapped_column(primary_key=True, comment='Unique identifier of transformation')
    project_id : Mapped[int] = mapped_column(sa.ForeignKey('projects.id'))
    task_id : Mapped[int] = mapped_column(sa.ForeignKey('tasks.id'))

    extraction_method : Mapped[str] = mapped_column(comment='Method used to extract the screen from the image')
    top_right_x : Mapped[int] = mapped_column(comment='X value of Top right corner of the screen in the image')
    top_right_y : Mapped[int] = mapped_column(comment='Y value of Top right corner of the screen in the image')
    top_left_x : Mapped[int] = mapped_column(comment='X value of Top left corner of the screen in the image')
    top_left_y : Mapped[int] = mapped_column(comment='Y value of Top left corner of the screen in the image')
    bottom_right_x : Mapped[int] = mapped_column(comment='X value of Bottom right corner of the screen in the image')
    bottom_right_y : Mapped[int] = mapped_column(comment='Y value of Bottom right corner of the screen in the image')
    botom_left_x : Mapped[int] = mapped_column(comment='X value of Bottom left corner of the screen in the image')
    bottom_left_y : Mapped[int] = mapped_column(comment='Y value of Bottom left corner of the screen in the image')

    used_image : Mapped[str] = mapped_column(comment='Image used to extract the screen')


    @classmethod
    def from_json(cls, data : dict):
        return cls(
            id = data.get("id"),
            project_id = data.get("project_id"),
            task_id = data.get("patient_id"),
            extraction_method = data.get("source"),
            top_left_x = data.get("corners")[0]["x"],
            top_left_y = data.get("corners")[0]["y"],
            top_right_x = data.get("corners")[1]["x"],
            top_right_y = data.get("corners")[1]["y"],
            bottom_right_x = data.get("corners")[2]["x"],
            bottom_right_y = data.get("corners")[2]["y"],
            botom_left_x = data.get("corners")[3]["x"],
            bottom_left_y = data.get("corners")[3]["y"],
            used_image = data.get("image_path")
        )
