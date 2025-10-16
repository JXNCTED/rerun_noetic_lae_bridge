#include "rerun_bridge/rerun_ros_interface.hpp"
#include "collection_adapters.hpp"

#include <cv_bridge/cv_bridge.h>
#include <ros/ros.h>
#include <rerun.hpp>

void log_imu(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const sensor_msgs::Imu::ConstPtr& msg
) {
    rec.set_time_seconds("timestamp", msg->header.stamp.toSec());

    rec.log(entity_path + "/x", rerun::Scalar(msg->linear_acceleration.x));
    rec.log(entity_path + "/y", rerun::Scalar(msg->linear_acceleration.y));
    rec.log(entity_path + "/z", rerun::Scalar(msg->linear_acceleration.z));
}

void log_image(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const sensor_msgs::Image::ConstPtr& msg
) {
    rec.set_time_seconds("timestamp", msg->header.stamp.toSec());

    // Depth images are 32-bit float (in meters) or 16-bit uint (in millimeters)
    // See: https://ros.org/reps/rep-0118.html
    if (msg->encoding == "16UC1") {
        cv::Mat img = cv_bridge::toCvCopy(msg)->image;
        rec.log(
            entity_path,
            rerun::DepthImage({static_cast<size_t>(img.rows), static_cast<size_t>(img.cols)}, rerun::TensorBuffer::u16(img)).with_meter(1000)
        );
    } else if (msg->encoding == "32FC1") {
        // NOTE this has not been tested
        cv::Mat img = cv_bridge::toCvCopy(msg)->image;
        rec.log(
            entity_path,
            rerun::DepthImage({static_cast<size_t>(img.rows), static_cast<size_t>(img.cols)}, rerun::TensorBuffer::f32(img)).with_meter(1.0)
        );
    } else {
        cv::Mat img = cv_bridge::toCvCopy(msg, "rgb8")->image;
        rec.log(
            entity_path,
            rerun::Image(tensor_shape(img), rerun::TensorBuffer::u8(img))
        );
    }
}

void log_pose_stamped(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const geometry_msgs::PoseStamped::ConstPtr& msg
) {
    rec.set_time_seconds("timestamp", msg->header.stamp.toSec());

    rec.log(
        entity_path,
        rerun::Transform3D(
            rerun::Vector3D(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z),
            rerun::Quaternion::from_wxyz(
                msg->pose.orientation.w,
                msg->pose.orientation.x,
                msg->pose.orientation.y,
                msg->pose.orientation.z
            )
        )
    );

    // this is a somewhat hacky way to get a trajectory visualization in Rerun
    // this should be be easier in the future, see https://github.com/rerun-io/rerun/issues/723
    std::string trajectory_entity_path = "/trajectories/" + entity_path;
    rec.log(
        trajectory_entity_path,
        rerun::Points3D(
            {{static_cast<float>(msg->pose.position.x),
              static_cast<float>(msg->pose.position.y),
              static_cast<float>(msg->pose.position.z)}}
        )
    );
}

void log_tf_message(
    const rerun::RecordingStream& rec,
    const std::map<std::string, std::string>& tf_frame_to_entity_path,
    const tf2_msgs::TFMessage::ConstPtr& msg
) {
    for (const auto& transform : msg->transforms) {
        if (tf_frame_to_entity_path.find(transform.child_frame_id) ==
            tf_frame_to_entity_path.end()) {
            ROS_WARN("No entity path for frame_id %s, skipping", transform.child_frame_id.c_str());
            continue;
        }

        rec.set_time_seconds("timestamp", transform.header.stamp.toSec());

        rec.log(
            tf_frame_to_entity_path.at(transform.child_frame_id),
            rerun::Transform3D(
                rerun::Vector3D(
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z
                ),
                rerun::Quaternion::from_wxyz(
                    transform.transform.rotation.w,
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z
                )
            )
        );
    }
}

void log_odometry(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const nav_msgs::Odometry::ConstPtr& msg
) {
    rec.set_time_seconds("timestamp", msg->header.stamp.toSec());

    rec.log(
        entity_path,
        rerun::Transform3D(
            rerun::Vector3D(
                msg->pose.pose.position.x,
                msg->pose.pose.position.y,
                msg->pose.pose.position.z
            ),
            rerun::Quaternion::from_wxyz(
                msg->pose.pose.orientation.w,
                msg->pose.pose.orientation.x,
                msg->pose.pose.orientation.y,
                msg->pose.pose.orientation.z
            )
        )
    );
}

void log_camera_info(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const sensor_msgs::CameraInfo::ConstPtr& msg
) {
    // Rerun uses column-major order for Mat3x3
    const std::array<float, 9> image_from_camera = {
        static_cast<float>(msg->K[0]),
        static_cast<float>(msg->K[3]),
        static_cast<float>(msg->K[6]),
        static_cast<float>(msg->K[1]),
        static_cast<float>(msg->K[4]),
        static_cast<float>(msg->K[7]),
        static_cast<float>(msg->K[2]),
        static_cast<float>(msg->K[5]),
        static_cast<float>(msg->K[8]),
    };
    rec.log(
        entity_path,
        rerun::Pinhole(image_from_camera)
            .with_resolution(static_cast<int>(msg->width), static_cast<int>(msg->height))
    );
}

void log_transform(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const geometry_msgs::TransformStamped& msg
) {
    rec.set_time_seconds("timestamp", msg.header.stamp.toSec());

    rec.log(
        entity_path,
        rerun::Transform3D(
            rerun::Vector3D(
                msg.transform.translation.x,
                msg.transform.translation.y,
                msg.transform.translation.z
            ),
            rerun::Quaternion::from_wxyz(
                msg.transform.rotation.w,
                msg.transform.rotation.x,
                msg.transform.rotation.y,
                msg.transform.rotation.z
            )
        )
    );
}

void log_point_cloud2(
    const rerun::RecordingStream& rec, const std::string& entity_path,
    const sensor_msgs::PointCloud2::ConstPtr& msg
) {
    rec.set_time_seconds("timestamp", msg->header.stamp.toSec());

    size_t x_offset, y_offset, z_offset, rgb_offset;
    bool has_x{false}, has_y{false}, has_z{false}, has_rgb{false};

    for (const auto& field : msg->fields) {
        if (field.name == "x") {
            x_offset = field.offset;
            if (field.datatype != sensor_msgs::PointField::FLOAT32) {
                rec.log(entity_path, rerun::TextLog("Only FLOAT32 x field supported"));
                return;
            }
            has_x = true;
        } else if (field.name == "y") {
            y_offset = field.offset;
            if (field.datatype != sensor_msgs::PointField::FLOAT32) {
                rec.log(entity_path, rerun::TextLog("Only FLOAT32 y field supported"));
                return;
            }
            has_y = true;
        } else if (field.name == "z") {
            z_offset = field.offset;
            if (field.datatype != sensor_msgs::PointField::FLOAT32) {
                rec.log(entity_path, rerun::TextLog("Only FLOAT32 z field supported"));
                return;
            }
            has_z = true;
        } else if (field.name == "rgb") {
            if (field.datatype == sensor_msgs::PointField::UINT32 ||
                field.datatype == sensor_msgs::PointField::FLOAT32) {
                has_rgb = true;
                rgb_offset = field.offset;
            } else {
                rec.log(entity_path, rerun::TextLog("Only UINT32 and FLOAT32 rgb field supported"));
                continue;
            }
        }
    }

    if (!has_x || !has_y || !has_z) {
        rec.log(
            entity_path,
            rerun::TextLog("Currently only PointCloud2 messages with x, y, z fields are supported")
        );
        return;
    }

    std::vector<rerun::Position3D> points(msg->width * msg->height);
    std::vector<rerun::Radius> radii(msg->width * msg->height);
    std::vector<rerun::Color> colors;

    if (has_rgb) {
        rerun::TextLog("DEBUG: has_rgb");
        colors.reserve(msg->width * msg->height);
    }

    for (size_t i = 0; i < msg->height; ++i) {
        for (size_t j = 0; j < msg->width; ++j) {
            auto point_offset = i * msg->row_step + j * msg->point_step;
            rerun::Position3D position;
            // TODO(leo) if xyz are consecutive fields we can do this in a single memcpy
            std::memcpy(&position.xyz.xyz[0], &msg->data[point_offset + x_offset], sizeof(float));
            std::memcpy(&position.xyz.xyz[1], &msg->data[point_offset + y_offset], sizeof(float));
            std::memcpy(&position.xyz.xyz[2], &msg->data[point_offset + z_offset], sizeof(float));
            if (has_rgb) {
                uint8_t bgra[4];
                std::memcpy(&bgra, &msg->data[point_offset + rgb_offset], sizeof(uint32_t));
                colors.emplace_back(rerun::Color(bgra[2], bgra[1], bgra[0]));
            }
            points[i * msg->width + j] = position;
            radii[i * msg->width + j] = rerun::Radius(0.1);
        }
    }

    rec.log(entity_path, rerun::Points3D(points).with_colors(colors).with_radii(radii));

}
