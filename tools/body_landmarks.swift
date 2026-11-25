// Read one local image. Vision's bundled 2D detector requires no uploaded media.
import Foundation
import Vision

let request = VNDetectHumanBodyPoseRequest()
request.revision = VNDetectHumanBodyPoseRequestRevision1
let handler = VNImageRequestHandler(data: FileHandle.standardInput.readDataToEndOfFile())
try handler.perform([request])
let joints: [(String, VNHumanBodyPoseObservation.JointName)] = [
    ("root", .root), ("neck", .neck), ("head", .nose),
    ("ls", .leftShoulder), ("le", .leftElbow), ("lw", .leftWrist),
    ("rs", .rightShoulder), ("re", .rightElbow), ("rw", .rightWrist),
    ("lh", .leftHip), ("lk", .leftKnee), ("lf", .leftAnkle),
    ("rh", .rightHip), ("rk", .rightKnee), ("rf", .rightAnkle)
]
var bodies = [[String: [Double]]]()
for obs in request.results ?? [] {
    let points = try obs.recognizedPoints(.all)
    var body = [String: [Double]]()
    for (name, joint) in joints {
        if let point = points[joint], point.confidence >= 0.35 {
            body[name] = [Double(point.location.x), 1 - Double(point.location.y)]
        }
    }
    if body["root"] != nil && body.count >= 5 { bodies.append(body) }
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: bodies))
