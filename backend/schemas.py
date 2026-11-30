"""Pydantic schemas for AUTOSENSE AI API requests and responses."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ConditionType = Literal["NORMAL", "WARNING", "CRITICAL"]
ScenarioType = Literal["NORMAL", "WARNING", "CRITICAL"]


class SensorReadingInput(BaseModel):
    """Input payload for vehicle sensor telemetry analysis."""

    engine_temp: float = Field(
        ...,
        ge=20.0,
        le=160.0,
        description="Engine operating temperature in degrees Celsius (°C)",
        examples=[90.0],
    )
    engine_rpm: float = Field(
        ...,
        ge=0.0,
        le=8500.0,
        description="Engine speed in revolutions per minute (RPM)",
        examples=[2100.0],
    )
    battery_voltage: float = Field(
        ...,
        ge=6.0,
        le=18.0,
        description="Electrical system / battery voltage in Volts (V)",
        examples=[13.9],
    )
    engine_vibration: float = Field(
        ...,
        ge=0.0,
        le=20.0,
        description="Engine vibration RMS velocity in mm/s",
        examples=[1.4],
    )
    oil_pressure: float = Field(
        ...,
        ge=0.0,
        le=120.0,
        description="Engine oil pressure in PSI",
        examples=[42.0],
    )
    coolant_temp: float = Field(
        ...,
        ge=20.0,
        le=150.0,
        description="Coolant temperature in degrees Celsius (°C)",
        examples=[86.0],
    )
    vehicle_speed: float = Field(
        ...,
        ge=0.0,
        le=260.0,
        description="Vehicle ground speed in km/h",
        examples=[62.0],
    )


class AbnormalParameter(BaseModel):
    """Details of a single out-of-range or elevated sensor reading."""

    parameter: str
    label: str
    value: float
    unit: str
    normal_range: str
    severity: Literal["WARNING", "CRITICAL"]
    direction: Literal["HIGH", "LOW"]
    subsystem: str
    message: str


class ScoreBreakdownItem(BaseModel):
    """Explainable health score penalty item."""

    parameter: str
    label: str
    penalty: float
    reason: str


class SubsystemStatus(BaseModel):
    """Diagnostic status summary for a major vehicle subsystem."""

    engine: ConditionType
    battery: ConditionType
    cooling: ConditionType
    oil: ConditionType


class PredictionResult(BaseModel):
    """Complete ML prediction and explainable vehicle health assessment."""

    condition: ConditionType
    confidence: float
    probabilities: Dict[str, float]
    health_score: int
    health_grade: str
    score_explanation: str
    score_breakdown: List[ScoreBreakdownItem]
    abnormal_parameters: List[AbnormalParameter]
    possible_causes: List[str]
    recommended_actions: List[str]
    subsystem_status: SubsystemStatus
    model_disclaimer: str


class ReplayInfo(BaseModel):
    """Metadata describing active drive-log CSV replay playback."""

    mode: str
    log_name: str
    frame: int
    total_frames: int


class ReplayStartRequest(BaseModel):
    """Request payload to start playback of a built-in drive log CSV."""

    log_name: str = Field(..., min_length=1, max_length=120)


class ReplayUploadRequest(BaseModel):
    """Request payload to upload and play a custom 7-column CSV drive log."""

    filename: str = Field(default="uploaded_drive.csv", max_length=120)
    csv_content: str = Field(..., min_length=10, max_length=500_000)


class DiagnosticResponse(BaseModel):
    """Response wrapper for live readings, manual analysis, replay, and simulation."""

    report_id: Optional[int] = None
    timestamp: str
    vehicle_id: str
    source: Literal["live_simulation", "scenario_simulation", "manual_input", "drive_replay"]
    scenario: Optional[str] = None
    demo_mode: bool = True
    replay_info: Optional[ReplayInfo] = None
    sensors: SensorReadingInput
    prediction: PredictionResult


class SimulateRequest(BaseModel):
    """Request body for triggering a simulated scenario reading."""

    scenario: Optional[ScenarioType] = Field(
        default=None,
        description="Simulation scenario: NORMAL, WARNING, or CRITICAL",
    )
    save_to_history: bool = Field(
        default=True,
        description="Whether to persist this diagnostic snapshot in SQLite history",
    )


class HistoryRecord(BaseModel):
    """Persisted diagnostic history record returned from SQLite."""

    id: int
    timestamp: str
    vehicle_id: str
    source: str
    scenario: Optional[str] = None
    health_score: int
    health_grade: str
    condition: ConditionType
    confidence: float
    sensors: SensorReadingInput
    abnormal_parameters: List[AbnormalParameter]
    possible_causes: List[str]
    recommended_actions: List[str]
    probabilities: Dict[str, float]


class DashboardStats(BaseModel):
    """Aggregated diagnostic statistics stored in SQLite."""

    total_checks: int
    normal_count: int
    warning_count: int
    critical_count: int
    average_health_score: Optional[float] = None
    latest_condition: Optional[str] = None
    latest_health_score: Optional[int] = None
    latest_timestamp: Optional[str] = None
    demo_mode: bool = True


class ModelMetricsResponse(BaseModel):
    """Evaluation metrics and metadata of the trained synthetic ML model."""

    model_type: str
    trained_at: str
    dataset_type: str
    total_samples: int
    train_samples: int
    test_samples: int
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    per_class_metrics: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]
    class_labels: List[str]
    feature_importances: Dict[str, float]
    disclaimer: str
